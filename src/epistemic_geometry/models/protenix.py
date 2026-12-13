"""models.protenix — Protenix adapter (SCORE-ONLY; is_activation_probed=False). interfaces.md §3.

Protenix is an open, runnable AlphaFold3-equivalent (ByteDance). In this project it is used
**score-only**: we parse its confidence JSON and predicted mmCIF and expose pLDDT / pTM / ipTM /
PAE and the token->residue map. Its residual stream is not probed here, so `hook_single` /
`hook_pair` raise `NotImplementedError`. (AF3 aliases to Protenix / OpenFold3 wherever a runnable
model is required — see `models.af3`.)

Importing this module needs numpy only (the mmCIF reader is stdlib). Output-field names are
unverified and marked `# TODO(weights): confirm`.
"""
from __future__ import annotations

import os

import numpy as np

from .base import RunOutput, TokenMap
from ._scoreonly import ScoreOnlyAdapter, load_confidence_json, token_map_from_cif

__all__ = ["ProtenixAdapter"]

# ============================================================================ #
# UNVERIFIED OUTPUT FACTS — confirm against real Protenix outputs.
# ============================================================================ #
_SUMMARY_JSON = "{name}_summary_confidence.json"  # TODO(weights): confirm Protenix summary-confidence filename
_MODEL_CIF = "{name}_model.cif"  # TODO(weights): confirm Protenix predicted-structure filename
_FULL_JSON = "{name}_full_data.json"  # TODO(weights): confirm per-token confidence filename (pLDDT/PAE)
_FIELD_MAP = {  # TODO(weights): confirm Protenix summary JSON keys -> our score names
    "ptm": "ptm",
    "iptm": "iptm",
}
_PLDDT_KEY = "plddt"  # TODO(weights): confirm per-token pLDDT key in the full-data JSON
_PAE_KEY = "pae"  # TODO(weights): confirm PAE matrix key in the full-data JSON
_FORWARD_PROTOCOL = "diffusion"  # TODO(weights): confirm (AF3-style diffusion decoder)
# ============================================================================ #


class ProtenixAdapter(ScoreOnlyAdapter):
    """Parses Protenix outputs; exposes scores + token map. Not activation-probed."""

    forward_protocol = _FORWARD_PROTOCOL

    def __init__(self, name: str = "protenix") -> None:
        self.name = name
        self.n_layers = 0  # not probed
        self.d_single = 0
        self.d_pair = None

    def _resolve(self, inputs) -> tuple[str, str, str]:
        """Return (summary_json, model_cif, full_json) from an inputs spec."""
        if isinstance(inputs, dict) and "summary_json" in inputs and "model_cif" in inputs:
            return (
                inputs["summary_json"],
                inputs["model_cif"],
                inputs.get("full_json", ""),
            )
        if isinstance(inputs, dict) and "output_dir" in inputs:
            d = inputs["output_dir"]
            if not os.path.isdir(d):
                raise FileNotFoundError(
                    f"Protenix output_dir not found: {d!r}. Protenix is used score-only here: point "
                    f"run() at a directory containing the Protenix summary-confidence JSON and the "
                    f"predicted mmCIF."
                )
            stem = inputs.get("name", "")
            summ = os.path.join(d, inputs.get("summary_json", _SUMMARY_JSON.format(name=stem)))
            cif = os.path.join(d, inputs.get("model_cif", _MODEL_CIF.format(name=stem)))
            full = os.path.join(d, inputs.get("full_json", _FULL_JSON.format(name=stem)))
            return summ, cif, full
        raise ValueError(
            "ProtenixAdapter.run expects a dict with 'output_dir' (and optional 'name'), or explicit "
            "'summary_json' and 'model_cif' paths."
        )

    def run(self, inputs) -> RunOutput:
        summ_path, cif_path, full_path = self._resolve(inputs)
        summary = load_confidence_json(summ_path)
        tokens = token_map_from_cif(cif_path)

        scores: dict[str, np.ndarray] = {}
        for json_key, our_name in _FIELD_MAP.items():
            if json_key in summary:
                scores[our_name] = np.asarray(summary[json_key], dtype=np.float64)

        if full_path and os.path.exists(full_path):
            full = load_confidence_json(full_path)
            if _PLDDT_KEY in full:
                scores["plddt"] = np.asarray(full[_PLDDT_KEY], dtype=np.float64)
            if _PAE_KEY in full:
                scores["pae"] = np.asarray(full[_PAE_KEY], dtype=np.float64)

        return RunOutput(
            model=self.name,
            n_tokens=len(tokens),
            forward_protocol=self.forward_protocol,
            tokens=tokens,
            single=None,
            pair=None,
            scores=scores,
            raw={"summary_json": summ_path, "model_cif": cif_path, "full_json": full_path, "summary": summary},
        )

    def extract_scores(self, out: RunOutput) -> dict[str, np.ndarray]:
        return dict(out.scores)

    def token_map(self, out: RunOutput) -> TokenMap:
        if out.tokens is None:
            raise ValueError("RunOutput carries no token map")
        return out.tokens
