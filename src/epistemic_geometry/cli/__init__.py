"""cli: the Plan-1 verbs + reproducibility runner (interfaces.md §9).

The console scripts (``eg-freeze-splits``, ``eg-cache``, ``eg-probe-atlas``, ``eg-truthconf``,
``eg-dict``, ``eg-sweep``, ``eg-atlas-table``, ``eg-persistence``, ``eg-wraparound``, ``eg-smoke``)
are wired in ``pyproject.toml`` to the shims in :mod:`epistemic_geometry.cli.main`. Every verb runs
through :class:`epistemic_geometry.cli._runner.RunContext`, which fixes the seeds, hash-verifies the
split before any fit, runs the M-H1 lints, and writes ``run_meta.json`` + ``REPORT.md``.

PyYAML is imported lazily (only when a ``.yaml`` config is actually loaded), so the weight-free
paths import with numpy/pandas alone.
"""
from ._runner import RunContext, load_config
from .main import main

__all__ = ["main", "RunContext", "load_config"]
