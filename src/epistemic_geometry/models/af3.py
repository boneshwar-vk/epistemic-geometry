"""models.af3 — AlphaFold3 adapter (SCORE-ONLY; is_activation_probed=False). interfaces.md §3.

AlphaFold3's weights are not openly runnable, and its residual stream is not exposed to this
project, so AF3 is **score-only**: we parse the confidence JSON and predicted mmCIF it (or its
server/pipeline) produces, and expose pLDDT / pTM / ipTM / PAE and the token->residue map. There
are no activation hooks — `hook_single`/`hook_pair` raise `NotImplementedError`.

Where a *runnable* AF3-equivalent is needed (to actually fold inputs), AF3 **aliases to Protenix /
OpenFold3** — see `models.protenix`. This adapter only reads already-produced AF3 outputs.

Importing this module needs numpy only (the mmCIF reader is stdlib). Output-field names are
unverified and marked `# TODO(weights): confirm`.
"""
from __future__ import annotations

import os

import numpy as np

from .base import RunOutput, TokenMap
from ._scoreonly import ScoreOnlyAdapter, load_confidence_json, token_map_from_cif

__all__ = ["AF3Adapter"]

# ============================================================================ #
# UNVERIFIED OUTPUT FACTS — confirm against real AF3 outputs.
# ============================================================================ #
_CONFIDENCE_JSON = "{name}_summary_confidences.json"  # TODO(weights): confirm AF3 confidence filename pattern
_MODEL_CIF = "{name}_model.cif"  # TODO(weights): confirm AF3 predicted-structure filename pattern
_FIELD_MAP = {  # TODO(weights): confirm AF3 summary-confidence JSON keys -> our score names
    "ptm": "ptm",
    "iptm": "iptm",
}
_RESIDUE_PLDDT_JSON = "{name}_confidences.json"  # TODO(weights): confirm per-residue/atom pLDDT + PAE file
_PLDDT_KEY = "atom_plddts"  # TODO(weights): confirm per-atom/residue pLDDT key
_PAE_KEY = "pae"  # TODO(weights): confirm PAE matrix key
_FORWARD_PROTOCOL = "diffusion"  # TODO(weights): confirm (AF3 uses a diffusion decoder)
# ============================================================================ #


class AF3Adapter(ScoreOnlyAdapter):
    """Parses AF3 outputs; exposes scores + token map. Not activation-probed."""

    forward_protocol = _FORWARD_PROTOCOL

    def __init__(self, name: str = "af3") -> None:
        self.name = name
        self.n_layers = 0  # not probed
        self.d_single = 0
        self.d_pair = None

    def _resolve(self, inputs) -> tuple[str, str]:
        """Return (confidence_json_path, model_cif_path) from an inputs spec.

        `inputs` is a dict with 'output_dir' (+ optional 'name' stem) or explicit
        'confidence_json'/'model_cif' paths.
        """
        if isinstance(inputs, dict) and "confidence_json" in inputs and "model_cif" in inputs:
            return inputs["confidence_json"], inputs["model_cif"]
        if isinstance(inputs, dict) and "output_dir" in inputs:
            d = inputs["output_dir"]
            if not os.path.isdir(d):
                raise FileNotFoundError(
                    f"AF3 output_dir not found: {d!r}. AF3 is score-only: point run() at a directory "
                    f"containing the AF3 confidence JSON and predicted mmCIF (produced by the AF3 "
                    f"server/pipeline, or by Protenix/OpenFold3 which AF3 aliases to for a runnable model)."
                )
            stem = inputs.get("name", "")
            conf = os.path.join(d, inputs.get("confidence_json", _CONFIDENCE_JSON.format(name=stem)))
            cif = os.path.join(d, inputs.get("model_cif", _MODEL_CIF.format(name=stem)))
            return conf, cif
        raise ValueError(
            "AF3Adapter.run expects a dict with 'output_dir' (and optional 'name'), or explicit "
            "'confidence_json' and 'model_cif' paths. AF3 is score-only — it parses outputs, it does "
            "not fold; use Protenix/OpenFold3 to produce them."
        )

    def run(self, inputs) -> RunOutput:
        conf_path, cif_path = self._resolve(inputs)
        summary = load_confidence_json(conf_path)
        tokens = token_map_from_cif(cif_path)

        scores: dict[str, np.ndarray] = {}
        for json_key, our_name in _FIELD_MAP.items():
            if json_key in summary:
                scores[our_name] = np.asarray(summary[json_key], dtype=np.float64)

        # per-residue pLDDT / PAE live in a separate (larger) confidences file when present
        res_conf = _RESIDUE_PLDDT_JSON.format(name=inputs.get("name", "") if isinstance(inputs, dict) else "")
        res_path = os.path.join(os.path.dirname(conf_path), res_conf)
        if os.path.exists(res_path):
            full = load_confidence_json(res_path)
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
            raw={"confidence_json": conf_path, "model_cif": cif_path, "summary": summary},
        )

    def extract_scores(self, out: RunOutput) -> dict[str, np.ndarray]:
        return dict(out.scores)

    def token_map(self, out: RunOutput) -> TokenMap:
        if out.tokens is None:
            raise ValueError("RunOutput carries no token map")
        return out.tokens
