"""data: activation caching (ESM3/Boltz) and physical ground truth (DSSP phi/psi, SASA; experimental Kd).

Public API (interfaces.md §1, §2, §4):
- cache:        CacheWriter, CacheReader, AlignResult
- splits:       SplitSpec, SplitManifest, freeze_split
- ground_truth: phi_psi, rel_sasa, secondary_structure, helix_phase, contacts
- targets:      TargetSpec, REGISTRY
"""
from __future__ import annotations

from .cache import AlignResult, CacheReader, CacheWriter
from .ground_truth import contacts, helix_phase, phi_psi, rel_sasa, secondary_structure
from .splits import SplitManifest, SplitSpec, freeze_split
from .targets import REGISTRY, TargetSpec

__all__ = [
    # cache
    "CacheWriter", "CacheReader", "AlignResult",
    # splits
    "SplitSpec", "SplitManifest", "freeze_split",
    # ground truth
    "phi_psi", "rel_sasa", "secondary_structure", "helix_phase", "contacts",
    # targets
    "TargetSpec", "REGISTRY",
]
