"""Leakage-aware splits: freeze a committed, hashed train/val/test manifest (interfaces.md §2).

Splits are a frozen, hashed, committed artifact produced BEFORE any fit or split-dependent
decision (plumbing contract #4). Assignment is at the CLUSTER level -- every item in a cluster
lands in the same split, so clusters are disjoint across train/val/test and nothing leaks.

Clustering is done upstream (MMseqs2 / CATH / PLINDER / PINDER / Bernett); this module does NOT
call those tools. It accepts ``items`` as records already carrying a precomputed ``cluster_id``,
a ``date`` (deposition date, for time-based holdout), a stable ``id``, and arbitrary covariate /
facet fields. Covariate/facet field names are RECORDED in the manifest but a split is NEVER
decided from a model score (guarded in :func:`freeze_split`).

``cw_slice_counts`` records, at freeze time, how many confidently-wrong candidates sit in each
split so the power of the truth-vs-confidence slice is known up front (plumbing contract #7),
not discovered in week 5. The gate from datasets.md is ~45-55 cases in the held-out slice.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

__all__ = ["SplitSpec", "SplitManifest", "freeze_split", "METHODS", "SPLITS"]

METHODS = ("mmseqs_time", "cath_domain", "plinder", "pinder", "bernett")
SPLITS = ("train", "val", "test")

# Confidently-wrong power gate (datasets.md "Minimum-N principle").
CW_MIN_NEEDED = 45

# Field-name tokens that mark a MODEL SCORE. A split may never be decided from -- nor may a
# covariate / facet be -- one of these (M-H1). Includes the ESM3 structure-token predictive
# entropy (a confidence signal, M6), so it too is refused as a split/covariate axis.
_MODEL_SCORE_NAMES = ("plddt", "ptm", "iptm", "pae", "ipsae", "affinity",
                      "struct_entropy", "entropy")


def _is_model_score_field(name: str) -> bool:
    n = str(name).lower()
    return n.startswith("score__") or n in _MODEL_SCORE_NAMES


@dataclass
class SplitSpec:
    name: str
    method: str
    params: dict
    identity_threshold: float | None = None
    time_cutoff: str | None = None

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.params is None:
            self.params = {}


@dataclass
class SplitManifest:
    spec: SplitSpec
    assignments: dict[str, str]        # item id -> "train"|"val"|"test"
    content_sha256: str
    counts: dict                       # per-split item/cluster counts
    cw_slice_counts: dict              # M7 confidently-wrong power accounting
    covariates: dict = field(default_factory=dict)  # recorded covariate/facet field names
    created: str = ""                  # ISO timestamp (metadata; NOT part of the content hash)

    # --- committed JSON I/O ----------------------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "spec": asdict(self.spec),
            "assignments": self.assignments,
            "content_sha256": self.content_sha256,
            "counts": self.counts,
            "cw_slice_counts": self.cw_slice_counts,
            "covariates": self.covariates,
            "created": self.created,
        }

    def write(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
        return path

    @classmethod
    def read(cls, path: str) -> "SplitManifest":
        with open(path) as f:
            d = json.load(f)
        spec = SplitSpec(**d["spec"])
        man = cls(
            spec=spec,
            assignments=d["assignments"],
            content_sha256=d["content_sha256"],
            counts=d["counts"],
            cw_slice_counts=d["cw_slice_counts"],
            covariates=d.get("covariates", {}),
            created=d.get("created", ""),
        )
        # Integrity: the committed hash must match the content it describes.
        recomputed = _content_sha256(spec, man.assignments)
        if recomputed != man.content_sha256:
            raise ValueError(
                f"split manifest hash mismatch on read: stored {man.content_sha256}, "
                f"recomputed {recomputed} (the committed split was edited)."
            )
        return man

    def verify(self) -> bool:
        return _content_sha256(self.spec, self.assignments) == self.content_sha256


# --------------------------------------------------------------------------- #
# Hashing (stable across runs/machines: hashlib, not Python's salted hash())
# --------------------------------------------------------------------------- #
def _content_sha256(spec: SplitSpec, assignments: dict[str, str]) -> str:
    payload = {
        "spec": {
            "name": spec.name, "method": spec.method, "params": spec.params,
            "identity_threshold": spec.identity_threshold, "time_cutoff": spec.time_cutoff,
        },
        "assignments": dict(sorted(assignments.items())),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cluster_u01(spec_name: str, cluster_id) -> float:
    """Deterministic uniform value in [0,1) for a cluster (stable hash of name|cluster)."""
    h = hashlib.sha256(f"{spec_name}|{cluster_id}".encode("utf-8")).hexdigest()
    return int(h[:16], 16) / float(1 << 64)


def _item_id(record: dict, index: int) -> str:
    for key in ("id", "row_id", "global_row_index", "domain_id", "system_id", "pdb_id", "chain_id"):
        if key in record and record[key] is not None:
            return str(record[key])
    return f"item{index}"


# --------------------------------------------------------------------------- #
# Freeze
# --------------------------------------------------------------------------- #
def freeze_split(spec: SplitSpec, items: list[dict]) -> SplitManifest:
    """Assign items to train/val/test at the cluster level; hash; return a committed manifest.

    Each record in ``items`` must carry ``cluster_id`` and (for time methods) ``date``, plus a
    stable identity (``id`` preferred). Fractions come from ``spec.params`` as ``train_frac`` /
    ``val_frac`` / ``test_frac`` (defaults 0.8 / 0.1 / 0.1).

    Per-cluster split decision, in priority order:
      1. explicit ``split`` field in the records (honours published de-leaked splits such as
         Bernett/PINDER/PLINDER). All items in a cluster must agree, else ValueError.
      2. time holdout (``spec.time_cutoff`` set): a cluster ENTIRELY on/after the cutoff goes to
         ``test`` (strict post-cutoff held-out); any cluster touching the pre-cutoff era goes to
         train/val only (never test) -- a mixed cluster could leak, so it is kept out of test.
      3. deterministic hash of (spec.name, cluster_id) into the fraction buckets.

    Covariate/facet field names from ``spec.params['covariates']`` / ``['facets']`` are recorded.
    A split is never decided from a model score (guarded here).
    """
    if not items:
        raise ValueError("freeze_split: items is empty")

    params = dict(spec.params or {})
    train_frac = float(params.get("train_frac", 0.8))
    val_frac = float(params.get("val_frac", 0.1))
    test_frac = float(params.get("test_frac", 0.1))
    tot = train_frac + val_frac + test_frac
    if tot <= 0:
        raise ValueError("freeze_split: split fractions must sum to a positive number")
    train_frac, val_frac, test_frac = train_frac / tot, val_frac / tot, test_frac / tot

    covariate_fields = list(params.get("covariates", []))
    facet_fields = list(params.get("facets", []))
    # Guard contract M-H1 (global invariant): a model score may NEVER be used as a split axis, a
    # covariate, OR a facet/category. We only ever split on cluster_id / date / an explicit 'split';
    # assert none of those is a model-score field, refuse a spec that tries to cluster or time-cut
    # on a model score, and refuse any model-score covariate/facet (a category is an annotation,
    # never a model output -- interfaces.md M-H1, assert_category_not_model_output).
    for banned_role, name in (("cluster", params.get("cluster_field", "cluster_id")),
                              ("time", params.get("date_field", "date"))):
        if _is_model_score_field(name):
            raise ValueError(
                f"freeze_split: refusing to use model-score field {name!r} as the {banned_role} "
                "key -- a model score may never be a split axis (interfaces.md M-H1)."
            )
    for role, names in (("covariate", covariate_fields), ("facet", facet_fields)):
        for name in names:
            if _is_model_score_field(name):
                raise ValueError(
                    f"freeze_split: refusing model-score field {name!r} as a {role} -- a model "
                    "score may never be a split, covariate, or facet/category (interfaces.md "
                    "M-H1). Categories/covariates come from external annotation, never a model "
                    "output."
                )

    cluster_field = params.get("cluster_field", "cluster_id")
    date_field = params.get("date_field", "date")

    # --- stable item ids + cluster grouping ------------------------------------------------- #
    ids: list[str] = []
    clusters: list = []
    seen: dict[str, int] = {}
    for idx, rec in enumerate(items):
        if cluster_field not in rec or rec[cluster_field] is None:
            raise ValueError(f"freeze_split: item {idx} missing {cluster_field!r}")
        iid = _item_id(rec, idx)
        if iid in seen:
            raise ValueError(
                f"freeze_split: duplicate item id {iid!r} (items must be uniquely identified; "
                "provide a distinct 'id' field)."
            )
        seen[iid] = idx
        ids.append(iid)
        clusters.append(rec[cluster_field])

    uniq_clusters = sorted({str(c) for c in clusters})

    # --- decide each cluster's split -------------------------------------------------------- #
    # explicit split, if any, must be cluster-consistent
    explicit: dict[str, str] = {}
    for rec, c in zip(items, clusters):
        if "split" in rec and rec["split"] is not None:
            s = str(rec["split"])
            if s not in SPLITS:
                raise ValueError(f"freeze_split: explicit split {s!r} not in {SPLITS}")
            prev = explicit.get(str(c))
            if prev is not None and prev != s:
                raise ValueError(
                    f"freeze_split: cluster {c!r} has conflicting explicit splits {prev!r}/{s!r} "
                    "-- a cluster cannot straddle splits."
                )
            explicit[str(c)] = s

    # per-cluster min date for the time holdout (None treated as pre-cutoff / unknown)
    cutoff = spec.time_cutoff
    cluster_min_date: dict[str, str | None] = {}
    if cutoff is not None:
        for rec, c in zip(items, clusters):
            d = rec.get(date_field)
            cur = cluster_min_date.get(str(c), "___unset___")
            if cur == "___unset___":
                cluster_min_date[str(c)] = d
            elif d is None or cur is None:
                cluster_min_date[str(c)] = None if (d is None or cur is None) else min(cur, d)
            else:
                cluster_min_date[str(c)] = min(cur, d)

    def _cluster_split(c: str) -> str:
        if c in explicit:
            return explicit[c]
        if cutoff is not None:
            mind = cluster_min_date.get(c)
            if mind is not None and str(mind) >= str(cutoff):
                return "test"  # strictly post-cutoff cluster
            # pre-cutoff / mixed / unknown-date cluster: train/val only (never test)
            u = _cluster_u01(spec.name, c)
            tv = train_frac + val_frac
            return "train" if u < (train_frac / tv if tv > 0 else 1.0) else "val"
        # fraction hash
        u = _cluster_u01(spec.name, c)
        if u < train_frac:
            return "train"
        if u < train_frac + val_frac:
            return "val"
        return "test"

    cluster_split = {c: _cluster_split(c) for c in uniq_clusters}
    assignments = {iid: cluster_split[str(c)] for iid, c in zip(ids, clusters)}

    # --- counts ----------------------------------------------------------------------------- #
    counts = {
        "n_items": len(ids),
        "n_clusters": len(uniq_clusters),
        "by_split": {
            s: {
                "items": sum(1 for v in assignments.values() if v == s),
                "clusters": sum(1 for cs in cluster_split.values() if cs == s),
            }
            for s in SPLITS
        },
    }

    cw_slice_counts = _cw_slice_counts(params, items, clusters, assignments, ids)

    covariates = {"covariate_fields": covariate_fields, "facet_fields": facet_fields}

    content_sha256 = _content_sha256(spec, assignments)
    return SplitManifest(
        spec=spec,
        assignments=assignments,
        content_sha256=content_sha256,
        counts=counts,
        cw_slice_counts=cw_slice_counts,
        covariates=covariates,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _cw_slice_counts(params: dict, items: list[dict], clusters: list,
                     assignments: dict[str, str], ids: list[str]) -> dict:
    """Count confidently-wrong candidates per split at freeze time (power accounting).

    Configure via ``spec.params['cw_slice'] = {'field': <name>}`` where the named field holds a
    truthy per-item flag marking a confidently-wrong candidate (e.g. a point mutant that wrecks
    ΔG while sequence barely moves). Must NOT be a model score (a model confidence can never
    define the slice at freeze time). If unconfigured, falls back to a 'cw_candidate' field if
    present. Always reports the per-split total so an underpowered held-out slice is flagged.
    """
    cfg = params.get("cw_slice") or {}
    field_name = cfg.get("field") if isinstance(cfg, dict) else None
    if field_name is None and items and "cw_candidate" in items[0]:
        field_name = "cw_candidate"

    by_split = {s: 0 for s in SPLITS}
    if field_name is not None:
        if _is_model_score_field(field_name):
            raise ValueError(
                f"cw_slice field {field_name!r} is a model score; the confidently-wrong slice "
                "must be defined from data/annotation, never from a model confidence."
            )
        for iid, rec in zip(ids, items):
            if bool(rec.get(field_name)):
                by_split[assignments[iid]] += 1

    test_count = by_split["test"]
    return {
        "config": {"field": field_name},
        "by_split": by_split,
        "total": sum(by_split.values()),
        "min_needed": CW_MIN_NEEDED,
        "test_powered": bool(field_name is not None and test_count >= CW_MIN_NEEDED),
        "note": (
            "configured" if field_name is not None else
            "no cw_slice field configured -- confidently-wrong power is UNKNOWN; set "
            "spec.params['cw_slice']={'field': <annotation flag>} before relying on Track-A."
        ),
    }
