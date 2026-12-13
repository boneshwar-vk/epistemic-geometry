"""models.base — the model-adapter contract (see docs/interfaces.md §3).

Every model the project probes is wrapped in a `ModelAdapter`. The adapter is the *only* place
that knows a model's internals: its forward protocol, residual-stream hook points, score fields,
and token<->residue mapping. Everything downstream (cache, probes, dictionaries, controls) talks
to models exclusively through this interface, so a new model is added by writing one adapter.

Dependency rule (binding, interfaces.md §top): this module and all adapters must *import* with
numpy alone. Heavy deps (torch, esm, boltz, chai) are imported **lazily inside real-adapter
methods only** — never at module import. `SyntheticAdapter` is pure numpy and backs all CI.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from epistemic_geometry.util import as_math, frac_depth

__all__ = [
    "RepSpec",
    "TokenMap",
    "RunOutput",
    "ModelAdapter",
    "AdapterDependencyError",
    "require_module",
]


# --------------------------------------------------------------------------- #
# Lazy-dependency helper (real adapters call this inside run()/hook_*)
# --------------------------------------------------------------------------- #
class AdapterDependencyError(RuntimeError):
    """Raised when a real adapter is invoked but its heavy dependency or weights are absent.

    The message is actionable (what to install / where to get the weights) so a caller who runs
    the weight-free pipeline gets a clear instruction rather than a bare ``ImportError``.
    """


def require_module(module_name: str, *, package: str, extra: str = "full", weights_note: str = ""):
    """Lazily import `module_name`, or raise an actionable `AdapterDependencyError`.

    Call this *inside* run()/hook_* — never at module import — so the package stays importable
    (and CI stays green) with numpy alone.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - exercised only when the dep is absent
        msg = (
            f"The {module_name!r} package is required to run this adapter but is not installed. "
            f"Install it with `pip install {package}` (or `pip install 'epistemic-geometry[{extra}]'`). "
            f"torch is intentionally absent from the weight-free core; only the real-model "
            f"adapters need it."
        )
        if weights_note:
            msg += " " + weights_note
        raise AdapterDependencyError(msg) from exc


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class RepSpec:
    """Which representation, from which layers, read under which forward protocol."""

    rep_kind: str  # "single" | "pair"
    layers: list[int]
    forward_protocol: str  # "full_visible" | "iterative" | "diffusion"


@dataclass
class TokenMap:
    """Maps each model token index -> (chain_id, auth_resi, insertion_code, is_ligand, is_modified, aa).

    The canonical residue join key (plumbing contract #1). Stored as parallel lists, one entry per
    model token, in model-token order. `token_index` is the model's own token position (0-based),
    which lets callers drop BOS/EOS/CLS or ligand/modified tokens before caching.

    ``aa`` carries each residue's amino-acid identity (one-letter or three-letter code) so a
    downstream residue JOIN can assert that two caches matched on ``(chain, resi, icode)`` describe
    the SAME residue (M6). A constant residue-offset mis-join (His-tag, auth≠label numbering) reads
    as high key-coverage while being silently wrong; carrying the sequence lets ``CacheReader.align``
    catch it. ``aa`` is optional: an empty string means "unknown" and is never asserted against.
    """

    chain_id: list[str]
    auth_resi: list[int]
    insertion_code: list[str]
    is_ligand: list[bool]
    is_modified: list[bool]
    token_index: list[int] | None = None
    aa: list[str] | None = None

    def __post_init__(self) -> None:
        n = len(self.chain_id)
        for attr in ("auth_resi", "insertion_code", "is_ligand", "is_modified"):
            if len(getattr(self, attr)) != n:
                raise ValueError(f"TokenMap field {attr!r} has length {len(getattr(self, attr))}, expected {n}")
        if self.token_index is None:
            self.token_index = list(range(n))
        elif len(self.token_index) != n:
            raise ValueError("TokenMap token_index length mismatch")
        if self.aa is None:
            self.aa = [""] * n  # unknown sequence identity (never asserted against)
        elif len(self.aa) != n:
            raise ValueError("TokenMap aa length mismatch")

    def __len__(self) -> int:
        return len(self.chain_id)

    def as_rows(self) -> list[dict]:
        """One dict per token — the `meta_rows` shape `CacheWriter.add_chain` expects."""
        return [
            {
                "token_index": self.token_index[i],
                "chain_id": self.chain_id[i],
                "auth_resi": self.auth_resi[i],
                "insertion_code": self.insertion_code[i],
                "is_ligand": self.is_ligand[i],
                "is_modified": self.is_modified[i],
                "aa": self.aa[i],
            }
            for i in range(len(self))
        ]

    @classmethod
    def trivial(cls, n_tokens: int, chain_id: str = "A", start_resi: int = 1,
                seq=None) -> "TokenMap":
        """A single-chain, gap-free, all-residue map (no ligands/modifications) — used by synthetic CI.

        ``seq`` (optional) is the per-residue amino-acid sequence (one entry per token). It carries
        the residue IDENTITY so a residue join can be sequence-checked (M6) even when only trivial
        structure numbering (1..n) is known — e.g. a sequence-only model whose input sequence is
        known but whose author/label residue numbering is not. Omit it to leave the sequence unknown.
        """
        aa = None
        if seq is not None:
            seq = list(seq)
            if len(seq) != n_tokens:
                raise ValueError(
                    f"TokenMap.trivial: seq length {len(seq)} != n_tokens {n_tokens}"
                )
            aa = [str(x) for x in seq]
        return cls(
            chain_id=[chain_id] * n_tokens,
            auth_resi=list(range(start_resi, start_resi + n_tokens)),
            insertion_code=[""] * n_tokens,
            is_ligand=[False] * n_tokens,
            is_modified=[False] * n_tokens,
            token_index=list(range(n_tokens)),
            aa=aa,
        )


@dataclass
class RunOutput:
    """The result of `ModelAdapter.run()` — the handle every other adapter method reads from.

    It is a plain container so that `extract_scores`/`token_map`/`hook_*` do not need to re-run the
    model. Real adapters stash per-layer activations here (or a raw forward handle in `raw`), and
    compute scores once in `run()`. `truth` is populated **only** by `SyntheticAdapter` (planted
    ground truth for CI); for real models, truth comes from the experimental structure
    (data/ground_truth.py), never from the model.
    """

    model: str  # provenance == producing adapter's .name
    n_tokens: int
    forward_protocol: str = "full_visible"
    tokens: TokenMap | None = None
    single: dict[int, np.ndarray] | None = None  # layer -> (n_tokens, d_single), stored fp16
    pair: dict[int, np.ndarray] | None = None  # layer -> (n_pairs, d_pair), interface subset only
    pair_index: np.ndarray | None = None  # (n_pairs, 2) row_i, row_j
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    truth: dict[str, np.ndarray] | None = None  # SyntheticAdapter only
    raw: Any = None  # adapter-specific raw forward handle (real adapters)


# --------------------------------------------------------------------------- #
# The adapter ABC
# --------------------------------------------------------------------------- #
class ModelAdapter(ABC):
    """Base contract. Subclasses set the five attributes and implement the five methods.

    Attributes
    ----------
    name : str                     provenance string stamped onto every score (`score__<name>__*`)
    n_layers : int                 number of probe-able layers
    d_single : int                 residue-level (single) representation width
    d_pair : int | None            interface-pair representation width (None if not pair-probed)
    is_activation_probed : bool    True -> hook_single/hook_pair are usable; False -> score-only
    """

    name: str
    n_layers: int
    d_single: int
    d_pair: int | None
    is_activation_probed: bool

    # -- abstract interface (interfaces.md §3) -- #
    @abstractmethod
    def run(self, inputs) -> RunOutput:
        """Run the model on `inputs`. Real adapters lazy-import torch/esm/boltz *here*."""

    @abstractmethod
    def extract_scores(self, out: RunOutput) -> dict[str, np.ndarray]:
        """Model-reported scores (pLDDT/pTM/ipTM/PAE/affinity/…). Provenance == self.name."""

    @abstractmethod
    def token_map(self, out: RunOutput) -> TokenMap:
        """The token->residue map for this run (plumbing contract #1)."""

    @abstractmethod
    def hook_single(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray]:
        """Residue-level activations {layer: (n_tokens, d_single)} in fp32. Activation-probed only."""

    @abstractmethod
    def hook_pair(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray] | None:
        """Interface-pair activations {layer: (n_pairs, d_pair)} in fp32, or None. Probed only."""

    # -- concrete helpers shared by all adapters -- #
    def layers(self) -> list[int]:
        """All probe-able layer indices, [0, n_layers)."""
        return list(range(self.n_layers))

    def frac_depth(self, layer: int) -> float:
        """Fractional depth of a layer in [0, 1] (cross-model comparisons use this, never raw l)."""
        return frac_depth(layer, self.n_layers)

    def rep_spec(
        self, rep_kind: str = "single", layers: list[int] | None = None, forward_protocol: str | None = None
    ) -> RepSpec:
        """The RepSpec for this adapter's single (or pair) representation."""
        return RepSpec(
            rep_kind=rep_kind,
            layers=self.layers() if layers is None else list(layers),
            forward_protocol=forward_protocol or getattr(self, "forward_protocol", "full_visible"),
        )

    def _require_probed(self) -> None:
        """Guard used by score-only adapters' hook_* overrides."""
        if not self.is_activation_probed:
            raise NotImplementedError(
                f"{self.name!r} is a score-only adapter (is_activation_probed=False): it exposes no "
                f"residual-stream activations. Use a sequence/structure adapter (esm3, boltz2) to probe "
                f"activations, and this adapter only for extract_scores/token_map."
            )

    @staticmethod
    def _as_fp32_layers(src: dict[int, np.ndarray], layers: list[int]) -> dict[int, np.ndarray]:
        """Slice requested layers from a cached dict and cast fp16-storage -> fp32-math."""
        out: dict[int, np.ndarray] = {}
        for l in layers:
            if l not in src:
                raise KeyError(f"layer {l} was not cached in this run (available: {sorted(src)})")
            out[l] = as_math(src[l])
        return out
