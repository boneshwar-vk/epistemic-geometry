"""models.esm3 — ESM3 adapter (sequence-only, activation-probed). See interfaces.md §3.

ESM3-open is the Track-A model. It is probed **sequence-only, structure track OFF** (a structure
track left on makes dihedral decoding trivial — an auto-reject, datasets.md §auto-reject trap 1).
Two confidence signals are cached from day one (plumbing contract #3, M6): the per-residue pLDDT
(confidence over the model's own predicted structure) **and** the structure-token predictive
entropy. The headline truth-vs-confidence claim depends on having a real `c`, so both are kept.

Dependency rule: torch / esm are imported **lazily inside run()/hook_***; importing this module
needs numpy only. Without the dep or weights, run() raises an actionable AdapterDependencyError.

ALL unverified model facts live in the constants block below; each is marked
`# TODO(weights): confirm` and must be checked against ESM3-open before any of them gates a result
(implementation.md §9).
"""
from __future__ import annotations

import os

import numpy as np

from .base import AdapterDependencyError, ModelAdapter, RunOutput, TokenMap, require_module

__all__ = ["ESM3Adapter"]

# ============================================================================ #
# UNVERIFIED MODEL FACTS — confirm against ESM3-open when weights land.
# Every value here is a guess from the public docs / plan and governs nothing until checked.
# ============================================================================ #
_D_MODEL = 1536  # TODO(weights): confirm ESM3-open residual-stream width (d_model)
_N_LAYERS = 48  # TODO(weights): confirm ESM3-open transformer block count
_FORWARD_PROTOCOL = "full_visible"  # TODO(weights): confirm one clean full-visible forward, structure track OFF
_RESIDUAL_HOOK = "transformer.blocks.{l}"  # TODO(weights): confirm residual-stream hook-point module path per block
_PLDDT_FIELD = "plddt"  # TODO(weights): confirm per-residue pLDDT attribute emitted on sequence-only input
_STRUCTURE_LOGITS_FIELD = "structure_logits"  # TODO(weights): confirm structure-token logits attr (for predictive entropy)
_STRUCTURE_TRACK_OFF = True  # TODO(weights): confirm how to disable the structure track at inference
_HF_MODEL_ID = "EvolutionaryScale/esm3-sm-open-v1"  # TODO(weights): confirm gated HF model id for ESM3-open
_WEIGHTS_ENV = "ESM3_WEIGHTS"  # TODO(weights): confirm env var / local path convention for cached weights
_SPECIAL_TOKEN_OFFSET = 1  # TODO(weights): confirm leading BOS/CLS token count to strip from residue rows
_HAS_TRAILING_EOS = True  # TODO(weights): confirm a trailing EOS token is appended (to strip)
# API surface (method / attribute names) -- isolated here so no unverified fact is buried in run().
_LOAD_ENTRYPOINT = "ESM3_sm_open_v1"  # TODO(weights): confirm esm.pretrained load entrypoint name
_FORWARD_METHOD = "forward_sequence_only"  # TODO(weights): confirm the sequence-only forward method name
_HIDDEN_STATES_ATTR = "hidden_states"  # TODO(weights): confirm per-layer residual attr (shape (n_layers, T, d))
# ============================================================================ #


class ESM3Adapter(ModelAdapter):
    """Sequence-only ESM3 adapter (activation-probed)."""

    is_activation_probed = True
    forward_protocol = _FORWARD_PROTOCOL

    def __init__(self, model_id: str = _HF_MODEL_ID, weights_path: str | None = None, device: str = "cpu") -> None:
        self.name = "esm3"
        self.n_layers = _N_LAYERS
        self.d_single = _D_MODEL
        self.d_pair = None  # ESM3 is probed single (residue) only in Track-A
        self.model_id = model_id
        self.weights_path = weights_path or os.environ.get(_WEIGHTS_ENV)
        self.device = device
        self._model = None  # lazily loaded torch module

    # ------------------------------------------------------------------ #
    def _load_model(self):
        """Lazy-load the ESM3 model; raise an actionable error if the dep/weights are missing."""
        if self._model is not None:
            return self._model
        torch = require_module(  # noqa: F841 - imported to fail fast with a clear message
            "torch", package="torch>=2.2", weights_note="ESM3-open also requires gated weights."
        )
        esm = require_module(
            "esm",
            package="esm",
            weights_note=(
                f"ESM3-open is gated: request access, then set {_WEIGHTS_ENV} to the weights path or "
                f"pass weights_path=..., and ensure the HF model {_HF_MODEL_ID!r} is downloaded."
            ),
        )
        try:
            # load entrypoint name is the isolated constant _LOAD_ENTRYPOINT (see top of module)
            model = getattr(esm.pretrained, _LOAD_ENTRYPOINT)(self.device)  # type: ignore[attr-defined]
        except Exception as exc:  # pragma: no cover - needs gated weights
            raise AdapterDependencyError(
                f"Failed to load ESM3-open ({self.model_id!r}). ESM3-open is gated — confirm access, "
                f"set {_WEIGHTS_ENV} or pass weights_path=, and verify the esm version. Underlying error: {exc}"
            ) from exc
        self._model = model
        return model

    # ------------------------------------------------------------------ #
    def run(self, inputs) -> RunOutput:  # pragma: no cover - requires torch + gated weights
        """Run a single sequence-only, structure-track-OFF forward and cache both confidence signals.

        `inputs` is a sequence string (or a dict with 'sequence'). Lazy-imports torch/esm.
        """
        torch = require_module("torch", package="torch>=2.2")
        model = self._load_model()

        sequence = inputs["sequence"] if isinstance(inputs, dict) else str(inputs)

        # Forward method / attribute names are the isolated constants _FORWARD_METHOD /
        # _HIDDEN_STATES_ATTR (top of module): no unverified fact is buried in this logic.
        captured: dict[int, "np.ndarray"] = {}
        with torch.no_grad():
            out = getattr(model, _FORWARD_METHOD)(  # type: ignore[attr-defined]
                sequence, return_hidden_states=True, structure_track=not _STRUCTURE_TRACK_OFF
            )

        # strip leading/trailing special tokens to residue rows
        lo = _SPECIAL_TOKEN_OFFSET
        hi = -(1 if _HAS_TRAILING_EOS else 0) or None
        hidden = getattr(out, _HIDDEN_STATES_ATTR)
        for l in range(self.n_layers):
            h = hidden[l][lo:hi]
            captured[l] = h.detach().float().cpu().numpy()

        plddt = getattr(out, _PLDDT_FIELD)[lo:hi].detach().float().cpu().numpy()
        logits = getattr(out, _STRUCTURE_LOGITS_FIELD)[lo:hi]
        struct_entropy = self._predictive_entropy(torch, logits)

        # ESM3 is probed SEQUENCE-ONLY: the author/label structure numbering is not known at this
        # weight-free boundary, so residue numbering stays trivial (1..n). But the amino-acid
        # IDENTITY *is* known -- it is exactly the input sequence -- so we carry it on the token map
        # so a downstream residue join can be sequence-checked (M6). We only attach the sequence when
        # its length matches the residue-row count after special-token stripping; if the (unverified)
        # _SPECIAL_TOKEN_OFFSET / _HAS_TRAILING_EOS constants are wrong the lengths disagree and we
        # fall back to no-AA trivial numbering rather than mis-pair residues to letters.
        # TODO(weights): confirm the residue-row count equals len(sequence) once ESM3-open lands,
        # and confirm whether real auth/label residue numbering is available to replace 1..n.
        n_res = captured[0].shape[0]
        seq = list(str(sequence)) if len(str(sequence)) == n_res else None
        tokens = TokenMap.trivial(n_res, seq=seq)
        return RunOutput(
            model=self.name,
            n_tokens=captured[0].shape[0],
            forward_protocol=self.forward_protocol,
            tokens=tokens,
            single={l: captured[l].astype(np.float16) for l in captured},
            scores={
                "plddt": np.asarray(plddt, dtype=np.float64),
                "struct_entropy": np.asarray(struct_entropy, dtype=np.float64),
            },
            raw=out,
        )

    @staticmethod
    def _predictive_entropy(torch, logits) -> "np.ndarray":  # pragma: no cover - needs torch
        """Shannon entropy of the per-residue structure-token distribution (nats)."""
        logp = torch.log_softmax(logits, dim=-1)
        p = logp.exp()
        ent = -(p * logp).sum(dim=-1)
        return ent.detach().float().cpu().numpy()

    # ------------------------------------------------------------------ #
    def extract_scores(self, out: RunOutput) -> dict[str, np.ndarray]:
        # both confidence signals, cached in run(); provenance == self.name at cache time
        return dict(out.scores)

    def token_map(self, out: RunOutput) -> TokenMap:
        if out.tokens is None:
            raise ValueError("RunOutput carries no token map")
        return out.tokens

    def hook_single(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray]:
        # Activations are captured in run(); torch is imported there. If a raw handle survives and a
        # layer was not materialised, re-materialisation would lazy-import torch here too.
        if out.single is None:
            raise AdapterDependencyError(
                "No activations on this RunOutput. Call ESM3Adapter.run() (requires torch + gated "
                "ESM3-open weights) before hook_single()."
            )
        return self._as_fp32_layers(out.single, list(layers))

    def hook_pair(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray] | None:
        return None  # ESM3 is probed single (residue) only
