"""models.boltz2 — Boltz-2 adapter (single + interface-pair, activation-probed). interfaces.md §3.

Boltz-2 is the Track-B co-folding model. It exposes both a residue-level single representation and
a pairwise (interface) representation, and reports affinity (log10 IC50) alongside the usual
confidence heads (pLDDT/pTM/ipTM/PAE/ipSAE). The forward protocol is *iterative* (recycling); the
recycle count and seed are **pinned**, and activations are cached at the **final** recycle so the
coordinate is read in the representation it was identified in (plumbing contract #2).

Pairs are cached as the **interface subset only** (never dense L×L) — the `pair_index` lists the
(row_i, row_j) residue pairs kept.

Dependency rule: torch / boltz are imported **lazily inside run()/hook_***; importing this module
needs numpy only. Without the dep or weights, run() raises an actionable AdapterDependencyError.

ALL unverified model facts are in the constants block; each is `# TODO(weights): confirm`.
"""
from __future__ import annotations

import os

import numpy as np

from .base import AdapterDependencyError, ModelAdapter, RunOutput, TokenMap, require_module

__all__ = ["Boltz2Adapter"]

# ============================================================================ #
# UNVERIFIED MODEL FACTS — confirm against Boltz-2 when weights land.
# ============================================================================ #
_D_SINGLE = 384  # TODO(weights): confirm Boltz-2 single (s_i) representation width
_D_PAIR = 128  # TODO(weights): confirm Boltz-2 pair (z_ij) representation width
_N_LAYERS = 48  # TODO(weights): confirm number of trunk/Pairformer blocks probed
_N_RECYCLE = 3  # TODO(weights): confirm the recycle count to pin
_SEED = 0  # pinned inference seed
_FORWARD_PROTOCOL = "iterative"  # recycling; cache at the final recycle  # TODO(weights): confirm
_SINGLE_HOOK = "trunk.blocks.{l}.single"  # TODO(weights): confirm single-rep residual hook path per block
_PAIR_HOOK = "trunk.blocks.{l}.pair"  # TODO(weights): confirm pair-rep hook path per block
_AFFINITY_FIELD = "affinity_pred_value"  # log10(IC50)  # TODO(weights): confirm field name + units (log10 IC50)
_CONFIDENCE_FIELDS = (  # TODO(weights): confirm the exact confidence field names Boltz-2 emits
    "plddt",
    "ptm",
    "iptm",
    "pae",
    "ipsae",
)
_HF_MODEL_ID = "boltz-community/boltz-2"  # TODO(weights): confirm distribution id / download route
_WEIGHTS_ENV = "BOLTZ2_WEIGHTS"  # TODO(weights): confirm env var / local cache path convention
# ============================================================================ #


class Boltz2Adapter(ModelAdapter):
    """Boltz-2 adapter (activation-probed: single + interface-pair)."""

    is_activation_probed = True
    forward_protocol = _FORWARD_PROTOCOL

    def __init__(
        self,
        weights_path: str | None = None,
        device: str = "cpu",
        n_recycle: int = _N_RECYCLE,
        seed: int = _SEED,
    ) -> None:
        self.name = "boltz2"
        self.n_layers = _N_LAYERS
        self.d_single = _D_SINGLE
        self.d_pair = _D_PAIR
        self.weights_path = weights_path or os.environ.get(_WEIGHTS_ENV)
        self.device = device
        self.n_recycle = int(n_recycle)  # pinned
        self.seed = int(seed)  # pinned
        self._model = None

    # ------------------------------------------------------------------ #
    def _load_model(self):
        if self._model is not None:
            return self._model
        require_module("torch", package="torch>=2.2")
        boltz = require_module(
            "boltz",
            package="boltz",
            weights_note=(
                f"Set {_WEIGHTS_ENV} to the Boltz-2 weights path or pass weights_path=, and make sure "
                f"the Boltz-2 weights/CCD cache are downloaded."
            ),
        )
        try:
            # TODO(weights): confirm the real load API and weights-path argument.
            model = boltz.load_boltz2(self.weights_path, device=self.device)  # type: ignore[attr-defined]
        except Exception as exc:  # pragma: no cover - needs weights
            raise AdapterDependencyError(
                f"Failed to load Boltz-2. Confirm the weights at {self.weights_path!r} (or set "
                f"{_WEIGHTS_ENV}) and the boltz version. Underlying error: {exc}"
            ) from exc
        self._model = model
        return model

    # ------------------------------------------------------------------ #
    def run(self, inputs) -> RunOutput:  # pragma: no cover - requires torch + weights
        """Run Boltz-2 with pinned recycle/seed; cache single + interface-pair reps at final recycle.

        `inputs` is the model's input spec (e.g. a dict of sequences/ligand). Lazy-imports torch/boltz.
        """
        torch = require_module("torch", package="torch>=2.2")
        model = self._load_model()

        with torch.no_grad():
            # TODO(weights): confirm the forward API, how to pin recycles/seed, and how to request
            # per-block single + pair activations at the final recycle.
            out = model.predict(  # type: ignore[attr-defined]
                inputs,
                recycling_steps=self.n_recycle,
                seed=self.seed,
                return_representations=True,
            )

        single = {l: np.asarray(out.single_repr[l], dtype=np.float16) for l in range(self.n_layers)}
        pair_index = np.asarray(out.interface_pairs, dtype=np.int64)  # (n_pairs, 2) row_i,row_j
        pair = {
            l: np.asarray(out.pair_repr[l], dtype=np.float16)  # already subset to interface pairs
            for l in range(self.n_layers)
        }

        scores: dict[str, np.ndarray] = {_AFFINITY_FIELD: np.asarray(getattr(out, _AFFINITY_FIELD), dtype=np.float64)}
        for fld in _CONFIDENCE_FIELDS:
            if hasattr(out, fld):
                scores[fld] = np.asarray(getattr(out, fld), dtype=np.float64)

        tokens = self._token_map_from_output(out)
        return RunOutput(
            model=self.name,
            n_tokens=len(tokens),
            forward_protocol=self.forward_protocol,
            tokens=tokens,
            single=single,
            pair=pair,
            pair_index=pair_index,
            scores=scores,
            raw=out,
        )

    @staticmethod
    def _token_map_from_output(out) -> TokenMap:  # pragma: no cover - needs weights
        # TODO(weights): confirm Boltz-2 token metadata fields (chain, residue id, ligand flags).
        n = len(out.token_chain_ids)
        return TokenMap(
            chain_id=list(out.token_chain_ids),
            auth_resi=list(out.token_resids),
            insertion_code=[""] * n,
            is_ligand=list(out.token_is_ligand),
            is_modified=[False] * n,
            token_index=list(range(n)),
        )

    # ------------------------------------------------------------------ #
    def extract_scores(self, out: RunOutput) -> dict[str, np.ndarray]:
        return dict(out.scores)

    def token_map(self, out: RunOutput) -> TokenMap:
        if out.tokens is None:
            raise ValueError("RunOutput carries no token map")
        return out.tokens

    def hook_single(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray]:
        if out.single is None:
            raise AdapterDependencyError(
                "No activations on this RunOutput. Call Boltz2Adapter.run() (requires torch + Boltz-2 "
                "weights) before hook_single()."
            )
        return self._as_fp32_layers(out.single, list(layers))

    def hook_pair(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray] | None:
        if out.pair is None:
            raise AdapterDependencyError(
                "No pair activations on this RunOutput. Call Boltz2Adapter.run() (requires torch + "
                "Boltz-2 weights) before hook_pair()."
            )
        return self._as_fp32_layers(out.pair, list(layers))
