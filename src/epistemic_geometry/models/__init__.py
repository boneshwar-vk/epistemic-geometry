"""models: model adapters (interfaces.md §3).

The adapter is the only component that knows a model's internals. Downstream code talks to models
through `ModelAdapter` exclusively. `SyntheticAdapter` is pure numpy and backs all CI; the real
adapters import torch/esm/boltz lazily inside their methods, so this subpackage imports with numpy
alone.
"""
from .base import AdapterDependencyError, ModelAdapter, RepSpec, RunOutput, TokenMap
from .synthetic import SyntheticAdapter
from .esm3 import ESM3Adapter
from .boltz2 import Boltz2Adapter
from .af3 import AF3Adapter
from .protenix import ProtenixAdapter

__all__ = [
    "RepSpec",
    "TokenMap",
    "RunOutput",
    "ModelAdapter",
    "AdapterDependencyError",
    "SyntheticAdapter",
    "ESM3Adapter",
    "Boltz2Adapter",
    "AF3Adapter",
    "ProtenixAdapter",
]
