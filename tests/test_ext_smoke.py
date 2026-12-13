#!/usr/bin/env python3
"""pytest wrapper for the weight-free extended smoke (interfaces.md §10).

Runs the full ``experiments/ext_smoke/run_ext_smoke.py`` pipeline ONCE (cached at module scope)
and turns each of its invariant checks into an individual test, so a CI failure names the exact
pipeline invariant that broke. ``eg-smoke`` runs the same code; this is the pytest face of it.
"""
import importlib.util
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_REPO, "src"))


def _load_smoke():
    path = os.path.join(_REPO, "experiments", "ext_smoke", "run_ext_smoke.py")
    spec = importlib.util.spec_from_file_location("eg_ext_smoke_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SMOKE = _load_smoke()
_RESULT = None
_CHECKS = None


def _results():
    """Build the smoke once; reuse across tests (the pipeline run is the expensive part)."""
    global _RESULT, _CHECKS
    if _CHECKS is None:
        _RESULT = _SMOKE.run()
        _CHECKS = {name: (ok, detail) for name, ok, detail in _SMOKE.checks(_RESULT)}
    return _CHECKS


_NAMES = [
    "circularity_guard_self_score_trivial",
    "align_reports_coverage",
    "delta_ell_planted_sign_negative_both_models",
    "size_covariate_regressed_and_negative_control",
    "underpowered_strata_flagged",
    "forest_plot_renders",
    "phase0_mpu0_reproduce",
    "depth_sign_null_equal_depth_not_significant",
]


@pytest.mark.parametrize("name", _NAMES)
def test_ext_smoke_invariant(name):
    checks = _results()
    assert name in checks, f"check {name!r} not produced by the smoke"
    ok, detail = checks[name]
    assert ok, f"{name} FAILED: {detail}"


def test_ext_smoke_delta_ell_table_nonempty():
    _results()
    assert not _RESULT["sweep"].delta_ell.empty
    assert not _RESULT["sweep"].atlas.empty


def test_ext_smoke_gate_all_pass():
    """The composite GATE: every invariant must hold for the weight-free pipeline to be sound."""
    checks = _results()
    failed = [n for n, (ok, _d) in checks.items() if not ok]
    assert not failed, f"ext-smoke NO-GO; failed invariants: {failed}"


if __name__ == "__main__":
    sys.exit(0 if _SMOKE.main() else 1)
