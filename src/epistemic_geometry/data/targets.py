"""Targets registry (interfaces.md §4).

A ``TargetSpec`` names a quantity a probe/dictionary can be asked to recover and records:
- ``family``   -- "real" (an experimental/annotation ground truth) or "model_score"
                  (a model's own confidence/output; used as the `c` in truth-vs-confidence).
- ``level``    -- the native granularity: "residue" | "pair" | "global".
- ``isometry`` -- the read-out geometry the identity claim is judged under:
                  "none" | "circle" | "torus" | "monotone".
- ``producing_model`` -- for model_score targets, which model emits it (provenance). None for real.
- ``reduction`` -- how to collapse residue/pair values to a global scalar when a target is asked
                   for at a coarser level than its native one ("none" | "mean" | ...).

``REGISTRY`` holds the entries named in §4. Real-target entries never carry a producing model;
model_score entries always do (so they can be joined back to the provenance-stamped
``score__<producing_model>__<name>`` columns written by the cache).
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TargetSpec", "REGISTRY", "FAMILIES", "ISOMETRIES", "LEVELS", "MODEL_SCORE_NAMES",
           "score_column"]

FAMILIES = ("real", "model_score")
LEVELS = ("residue", "pair", "global")
ISOMETRIES = ("none", "circle", "torus", "monotone")


@dataclass(frozen=True)
class TargetSpec:
    name: str
    family: str            # "real" | "model_score"
    level: str             # "residue" | "pair" | "global"
    isometry: str          # "none" | "circle" | "torus" | "monotone"
    producing_model: str | None = None
    reduction: str = "none"  # residue/pair -> global reduction when needed

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"{self.name}: family must be one of {FAMILIES}, got {self.family!r}")
        if self.level not in LEVELS:
            raise ValueError(f"{self.name}: level must be one of {LEVELS}, got {self.level!r}")
        if self.isometry not in ISOMETRIES:
            raise ValueError(f"{self.name}: isometry must be one of {ISOMETRIES}, got {self.isometry!r}")
        # Provenance invariant: a model_score must name its producing model; a real target must not.
        if self.family == "model_score" and not self.producing_model:
            raise ValueError(f"{self.name}: model_score targets must set producing_model")
        if self.family == "real" and self.producing_model is not None:
            raise ValueError(f"{self.name}: real targets must not set producing_model")

    @property
    def is_model_score(self) -> bool:
        return self.family == "model_score"

    def score_column(self) -> str | None:
        """The provenance-stamped meta column this target reads, e.g. 'score__boltz2__plddt'."""
        if not self.is_model_score:
            return None
        return f"score__{self.producing_model}__{self.name}"


# Canonical producing model for the model-score targets. The co-folding model boltz2 emits the
# full confidence suite (pLDDT/pTM/ipTM/PAE/ipSAE/affinity); cf. the `score__boltz2__plddt`
# example in interfaces.md §1. (ESM3 also emits pLDDT; its columns are stamped score__esm3__plddt
# at cache time, independent of this registry default.)
_MS = "boltz2"

REGISTRY: dict[str, TargetSpec] = {
    # --- real (experimental / annotation ground truth) ---------------------------------------- #
    "phi_psi":      TargetSpec("phi_psi",      "real", "residue", "torus"),
    "helix_phase":  TargetSpec("helix_phase",  "real", "residue", "circle"),
    # rel_sasa is the non-periodic double-dissociation CONTROL (isometry "none").
    "rel_sasa":     TargetSpec("rel_sasa",     "real", "residue", "none"),
    "kd":           TargetSpec("kd",           "real", "global",  "monotone"),
    "stability_dg": TargetSpec("stability_dg", "real", "global",  "monotone"),
    "bsa":          TargetSpec("bsa",          "real", "global",  "none"),
    # --- model scores (the model's own confidence/output; provenance-stamped) ----------------- #
    "plddt":    TargetSpec("plddt",    "model_score", "residue", "monotone", _MS, reduction="mean"),
    "ptm":      TargetSpec("ptm",      "model_score", "global",  "monotone", _MS),
    "iptm":     TargetSpec("iptm",     "model_score", "global",  "monotone", _MS),
    "pae":      TargetSpec("pae",      "model_score", "pair",    "monotone", _MS, reduction="mean"),
    "ipsae":    TargetSpec("ipsae",    "model_score", "pair",    "monotone", _MS, reduction="mean"),
    "affinity": TargetSpec("affinity", "model_score", "global",  "monotone", _MS),
    # ESM3's SECOND confidence signal (M6): structure-token predictive entropy, a per-residue
    # confidence `c` cached alongside seq-only pLDDT with provenance (score__esm3__struct_entropy).
    # Lower entropy == more confident, so it reads as a monotone confidence axis like pLDDT.
    "struct_entropy": TargetSpec("struct_entropy", "model_score", "residue", "monotone", "esm3",
                                 reduction="mean"),
}

MODEL_SCORE_NAMES = tuple(name for name, spec in REGISTRY.items() if spec.is_model_score)


def score_column(producing_model: str, name: str) -> str:
    """Provenance-stamped meta column for a model score, for ANY (model, name) pair.

    ``TargetSpec.score_column()`` uses the registry's single canonical producer, so the same
    score emitted by more than one model (e.g. pLDDT from BOTH esm3 and boltz2) is not uniquely
    addressable through it. Use this resolver to name a specific producer's column — e.g.
    ``score_column("esm3", "plddt") == "score__esm3__plddt"`` vs
    ``score_column("boltz2", "plddt") == "score__boltz2__plddt"``. Both the within-model
    truth-vs-confidence leg and the non-circular cross-model leg depend on addressing a
    particular producing model, not just a score name.
    """
    if not producing_model:
        raise ValueError("producing_model is required (model scores are provenance-stamped)")
    return f"score__{producing_model}__{name}"
