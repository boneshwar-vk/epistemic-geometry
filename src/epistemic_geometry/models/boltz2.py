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
# API surface (function / method / attribute names) -- isolated here, never buried in run().
_LOAD_FN = "load_boltz2"  # TODO(weights): confirm the boltz load function name
_PREDICT_METHOD = "predict"  # TODO(weights): confirm the forward/predict method name
_SINGLE_REPR_ATTR = "single_repr"  # TODO(weights): confirm per-layer single-rep output attr (final recycle)
_PAIR_REPR_ATTR = "pair_repr"  # TODO(weights): confirm per-layer interface-pair output attr (final recycle)
_PAIR_INDEX_ATTR = "interface_pairs"  # TODO(weights): confirm interface (row_i,row_j) index attr
_TOKEN_CHAIN_ATTR = "token_chain_ids"  # TODO(weights): confirm per-token chain id attr
_TOKEN_RESI_ATTR = "token_resids"  # TODO(weights): confirm per-token residue id attr
_TOKEN_LIGAND_ATTR = "token_is_ligand"  # TODO(weights): confirm per-token ligand flag attr
_TOKEN_AA_ATTR = "token_restypes"  # TODO(weights): confirm per-token amino-acid identity attr (M6)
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
            # load function name is the isolated constant _LOAD_FN (see top of module)
            model = getattr(boltz, _LOAD_FN)(self.weights_path, device=self.device)  # type: ignore[attr-defined]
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
            # Method / attribute names are the isolated constants above; recycle+seed are the pinned
            # self.n_recycle / self.seed (diffusion-determinism carve-out M-S9: these reps are the
            # recycling TRUNK, deterministic given inputs+recycles -- cached at the FINAL recycle).
            out = getattr(model, _PREDICT_METHOD)(  # type: ignore[attr-defined]
                inputs,
                recycling_steps=self.n_recycle,
                seed=self.seed,
                return_representations=True,
            )

        single_src = getattr(out, _SINGLE_REPR_ATTR)
        pair_src = getattr(out, _PAIR_REPR_ATTR)
        single = {l: np.asarray(single_src[l], dtype=np.float16) for l in range(self.n_layers)}
        pair_index = np.asarray(getattr(out, _PAIR_INDEX_ATTR), dtype=np.int64)  # (n_pairs, 2)
        pair = {
            l: np.asarray(pair_src[l], dtype=np.float16)  # already subset to interface pairs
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
        # Token-metadata attribute names are the isolated constants _TOKEN_*_ATTR (top of module).
        chain_ids = list(getattr(out, _TOKEN_CHAIN_ATTR))
        resids = list(getattr(out, _TOKEN_RESI_ATTR))
        is_ligand = list(getattr(out, _TOKEN_LIGAND_ATTR))
        n = len(chain_ids)
        # Carry the per-token amino-acid identity when the model exposes it, so a residue join can
        # be sequence-checked (M6). Unknown -> "" (never asserted against). The attr name is the
        # TODO(weights)-marked _TOKEN_AA_ATTR; absent, we fall back to unknown rather than invent one.
        aa_src = getattr(out, _TOKEN_AA_ATTR, None)
        aa = [str(x) for x in aa_src] if aa_src is not None else None
        return TokenMap(
            chain_id=chain_ids,
            auth_resi=resids,
            insertion_code=[""] * n,
            is_ligand=is_ligand,
            is_modified=[False] * n,
            token_index=list(range(n)),
            aa=aa,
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
