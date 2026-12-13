"""Shared conventions imported by every module (see docs/interfaces.md)."""
from __future__ import annotations

import numpy as np

# Activations are stored fp16; ALL math is done in fp32/float64.
STORE = np.float16
MATH = np.float64


def as_math(x: np.ndarray) -> np.ndarray:
    """Cast to the math dtype (float64). Use on every array before projection/metric math."""
    return np.asarray(x, dtype=MATH)


def rng_for(seed: int) -> np.random.Generator:
    """The only sanctioned RNG constructor — no global RNG anywhere in the codebase."""
    return np.random.default_rng(int(seed))


def frac_depth(layer: int, n_layers: int) -> float:
    """Map a raw layer index to fractional depth in [0, 1] (L>=2). Cross-model depth uses this, never raw l."""
    if n_layers < 2:
        return 0.0
    return float(layer) / float(n_layers - 1)
