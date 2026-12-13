"""cli._runner -- the reproducibility harness every verb runs through (interfaces.md §9).

A verb never fits anything directly: it opens a :class:`RunContext`, which (plumbing contracts
#4 / #8):

  * fixes the seed set to ``[0, 1, 2, 3, 4]`` (overridable only for a declared reason);
  * HASH-VERIFIES the frozen split BEFORE any fit -- a cache/sweep may not run against a split
    whose committed content hash does not match, nor against one whose ``split_hash`` disagrees
    with a cache's MANIFEST;
  * runs the global M-H1 lints (``assert_no_score_as_split_or_covariate`` and
    ``assert_category_not_model_output``) on the config;
  * writes ``results/<phase>/<quantity>/<split>/<run_id>/{run_meta.json, REPORT.md}`` recording the
    code SHA, the full config, the split hash, the seeds, and the installed package versions.

YAML is loaded lazily (so the weight-free ``eg-smoke`` path imports with numpy/pandas alone, even
where PyYAML is not installed); JSON configs are always accepted.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

from epistemic_geometry.controls import (
    assert_category_not_model_output,
    assert_no_score_as_split_or_covariate,
)

__all__ = ["RunContext", "load_config", "code_sha", "pkg_versions", "verify_split",
           "assert_caches_under_split", "DEFAULT_SEEDS"]

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


# --------------------------------------------------------------------------- #
# config loading (YAML optional, JSON always)
# --------------------------------------------------------------------------- #
def load_config(path: str | None) -> dict:
    """Load a YAML or JSON config into a dict. ``None`` / missing -> empty dict.

    PyYAML is imported lazily and only for ``.yaml`` / ``.yml``; a ``.json`` config never needs it.
    """
    if not path:
        return {}
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    with open(path) as f:
        text = f.read()
    if path.lower().endswith(".json"):
        return json.loads(text) or {}
    try:
        import yaml  # lazy: weight-free verbs (eg-smoke) never reach here
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"loading the YAML config {path!r} requires PyYAML (`pip install pyyaml`); or pass a "
            ".json config. The weight-free eg-smoke path needs neither."
        ) from exc
    return yaml.safe_load(text) or {}


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def code_sha() -> str:
    """Git short SHA of the working tree, or a content hash of ``src/`` when git is unavailable."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT,
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=_REPO_ROOT,
                                   capture_output=True, text=True, timeout=5)
            suffix = "+dirty" if (dirty.returncode == 0 and dirty.stdout.strip()) else ""
            return out.stdout.strip() + suffix
    except Exception:
        pass
    # fallback: hash of the source tree (deterministic, git-independent)
    h = hashlib.sha256()
    src = os.path.join(_REPO_ROOT, "src")
    for root, _dirs, files in os.walk(src):
        for fn in sorted(files):
            if fn.endswith(".py"):
                p = os.path.join(root, fn)
                h.update(os.path.relpath(p, src).encode())
                with open(p, "rb") as fh:
                    h.update(fh.read())
    return "src-" + h.hexdigest()[:12]


def pkg_versions() -> dict:
    """Record the versions that produced an artifact (plumbing contract #8)."""
    vers = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "pyarrow", "matplotlib", "yaml", "epistemic_geometry"):
        try:
            m = __import__(mod)
            vers[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            vers[mod] = "absent"
    return vers


# --------------------------------------------------------------------------- #
# split verification (hash-before-any-fit)
# --------------------------------------------------------------------------- #
def verify_split(split_path: str | None, expected_hash: str | None = None):
    """Load and hash-verify a frozen split manifest BEFORE any fit (contract #4).

    Returns ``(manifest, split_hash)``. ``SplitManifest.read`` already recomputes and checks the
    committed content hash on read (raising if the file was edited). If ``expected_hash`` is given
    (e.g. a cache's recorded ``split_hash``), it must also match -- a cache fit against a different
    split than the one being analysed is a correctness bug, caught here.
    """
    if not split_path:
        return None, None
    from epistemic_geometry.data.splits import SplitManifest
    manifest = SplitManifest.read(split_path)  # raises on a tampered hash
    if not manifest.verify():
        raise ValueError(f"split manifest {split_path!r} failed hash verification.")
    if expected_hash is not None and str(expected_hash) != str(manifest.content_sha256):
        raise ValueError(
            f"split hash mismatch: expected {expected_hash!r} but the frozen split at "
            f"{split_path!r} hashes to {manifest.content_sha256!r}. Refusing to fit against a "
            "split different from the one the cache was built under (plumbing contract #4)."
        )
    return manifest, manifest.content_sha256


def assert_caches_under_split(readers: dict, *, frozen_split_hash: str | None,
                              split_path: str | None, analysis_split: str | None) -> None:
    """HARD-STOP (M1): refuse analysis unless every cache was built under the frozen split.

    The split-hash gate was decorative: an analysis verb loaded whatever ``split_tag`` was baked
    into a cache, never cross-checking the cache's recorded ``split_hash`` against the frozen split
    it claims to analyse -- so a cache frozen under a stale/leaky split was analysed anyway. This is
    the binding, called by every analysis verb AFTER opening readers and BEFORE any probe fit.

    Refuses (raises ``ValueError``), naming the frozen-split hash, the cache-recorded hash, and the
    analysis split, when:
      * the split is UNVERIFIABLE -- no frozen ``split_path`` was given, so there is no hash to bind
        against (silently proceeding is the leakage hole this closes);
      * a cache's MANIFEST records no ``split_hash`` (it cannot be shown to be built under the split);
      * a cache's recorded ``split_hash`` disagrees with the frozen split's hash.
    """
    if not frozen_split_hash:
        raise ValueError(
            "leakage guard (M1): refusing to fit -- no verified frozen split is bound to this "
            f"analysis (split_path={split_path!r}, analysis split={analysis_split!r}). A frozen, "
            "hashed split manifest is REQUIRED before any fit (plumbing contract #4); the split "
            "hash cannot be verified, so analysis is refused rather than silently proceeding. Set "
            "the config's 'split_path' to the frozen split manifest the caches were built under."
        )
    for model, reader in readers.items():
        recorded = reader.manifest.get("split_hash") if hasattr(reader, "manifest") else None
        if not recorded or not str(recorded).strip():
            raise ValueError(
                f"leakage guard (M1): cache {model!r} records no split_hash in its MANIFEST, so it "
                "cannot be shown to have been built under the frozen split "
                f"({frozen_split_hash!r}); analysis split={analysis_split!r}. Rebuild the cache "
                "under a frozen split (eg-cache with split_path) before analysing it."
            )
        if str(recorded) != str(frozen_split_hash):
            raise ValueError(
                "leakage guard (M1): split-hash binding FAILED before any fit. "
                f"frozen-split hash = {frozen_split_hash!r} (from split_path={split_path!r}); "
                f"cache-recorded split_hash = {recorded!r} for model {model!r}; "
                f"analysis split = {analysis_split!r}. The cache was built under a DIFFERENT split "
                "than the one being analysed -- refusing to fit (a stale/leaky split would "
                "otherwise be analysed silently)."
            )


# --------------------------------------------------------------------------- #
# RunContext
# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    phase: str
    quantity: str
    split: str
    config: dict
    results_root: str = "results"
    seeds: list = field(default_factory=lambda: list(DEFAULT_SEEDS))
    run_id: str = ""
    code_sha: str = ""
    split_hash: str | None = None
    split_manifest: object = None
    split_path: str | None = None
    run_dir: str = ""
    _meta_extra: dict = field(default_factory=dict)

    @classmethod
    def open(cls, phase: str, quantity: str, split: str, config: dict | None = None, *,
             results_root: str = "results", seeds=None, split_path: str | None = None,
             expected_split_hash: str | None = None, run_id: str | None = None) -> "RunContext":
        """Open a run: run the M-H1 lints, hash-verify the split, and create the run directory.

        No fit should happen before this returns -- the lints and the split hash-check are the
        gate. Raises (and writes nothing) if a lint trips or the split fails verification.
        """
        config = dict(config or {})
        # M-H1 global lints BEFORE anything is fit (interfaces.md §8).
        assert_no_score_as_split_or_covariate(config)
        assert_category_not_model_output(config)

        resolved_split_path = split_path or config.get("split_path")
        manifest, split_hash = verify_split(resolved_split_path, expected_split_hash)

        ctx = cls(
            phase=phase, quantity=quantity, split=split, config=config,
            results_root=results_root,
            seeds=(list(seeds) if seeds is not None else list(DEFAULT_SEEDS)),
            run_id=run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            code_sha=code_sha(),
            split_hash=split_hash,
            split_manifest=manifest,
            split_path=resolved_split_path,
        )
        ctx.run_dir = os.path.join(results_root, _safe(phase), _safe(quantity), _safe(split),
                                   ctx.run_id)
        os.makedirs(ctx.run_dir, exist_ok=True)
        return ctx

    def bind_caches(self, readers: dict) -> None:
        """Cross-check every cache's recorded split_hash against this run's frozen split (M1).

        HARD-STOP before any fit: raises if the split is unverifiable, or if any cache was built
        under a different split than the one being analysed. Every analysis verb calls this right
        after opening its readers and before it fits anything -- this is the fit-time enforcement of
        the leakage-safety gate the :class:`RunContext` docstring promises (plumbing contract #4).
        """
        assert_caches_under_split(readers, frozen_split_hash=self.split_hash,
                                  split_path=self.split_path, analysis_split=self.split)

    # -- artifact writers -- #
    def path(self, *parts) -> str:
        return os.path.join(self.run_dir, *parts)

    def add_meta(self, **kw) -> None:
        self._meta_extra.update(kw)

    def run_meta(self) -> dict:
        meta = {
            "phase": self.phase, "quantity": self.quantity, "split": self.split,
            "run_id": self.run_id, "code_sha": self.code_sha, "split_hash": self.split_hash,
            "seeds": self.seeds, "config": self.config,
            "package_versions": pkg_versions(),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        meta.update(self._meta_extra)
        return meta

    def write_meta(self) -> str:
        p = self.path("run_meta.json")
        with open(p, "w") as f:
            json.dump(self.run_meta(), f, indent=2, sort_keys=True, default=str)
        return p

    def write_report(self, body: str, *, title: str | None = None) -> str:
        p = self.path("REPORT.md")
        header = (
            f"# {title or (self.phase + ' / ' + self.quantity)}\n\n"
            f"- run_id: `{self.run_id}`\n"
            f"- phase / quantity: `{self.phase}` / `{self.quantity}`\n"
            f"- split: `{self.split}`  (hash `{self.split_hash}`)\n"
            f"- code_sha: `{self.code_sha}`\n"
            f"- seeds: `{self.seeds}`\n\n"
        )
        with open(p, "w") as f:
            f.write(header + body.rstrip() + "\n")
        return p

    def finish(self, body: str, *, title: str | None = None) -> dict:
        """Write both run_meta.json and REPORT.md; return the paths."""
        return {"run_meta": self.write_meta(),
                "report": self.write_report(body, title=title),
                "run_dir": self.run_dir}


def _safe(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-._") else "_" for c in str(s))
