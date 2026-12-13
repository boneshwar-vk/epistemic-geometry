#!/usr/bin/env python3
"""pytest wrapper for the weight-free triad smoke (the C2/C3 GO/NO-GO matrix).

Runs ``experiments/triad_smoke/run_triad_smoke.py`` ONCE (cached at module scope) and turns each
GO/NO-GO check into an individual test, so a CI failure names the exact cell of the matrix that
broke. Mirrors tests/test_ext_smoke.py.
"""
import importlib.util
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_REPO, "src"))


def _load_smoke():
    path = os.path.join(_REPO, "experiments", "triad_smoke", "run_triad_smoke.py")
    spec = importlib.util.spec_from_file_location("eg_triad_smoke_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SMOKE = _load_smoke()
_RESULT = None
_CHECKS = None


def _results():
    """Build the smoke once; reuse across tests (the assembler bootstraps are the expensive part)."""
    global _RESULT, _CHECKS
    if _CHECKS is None:
        _RESULT = _SMOKE.run()
        _CHECKS = {name: (ok, detail) for name, ok, detail in _SMOKE.checks(_RESULT)}
    return _CHECKS


_NAMES = [
    "c3_go_real_second_axis_is_GO",
    "c3_nogo_two_heads_one_latent",
    "c3_nogo_label_not_exogenous_refused",
    "c3_nogo_type1_label_unrelated_not_significant",
    "c3_nogo_wellcalibrated_no_confident_errors",
    "c2_go_closed_loop_below_band_and_winds",
    "c2_nogo_open_loop_not_closed",
    "c2_path_closure_catches_out_and_back",
    "c2_betti_ring_vs_blob",
]


@pytest.mark.parametrize("name", _NAMES)
def test_triad_smoke_matrix_cell(name):
    checks = _results()
    assert name in checks, f"check {name!r} not produced by the triad smoke"
    ok, detail = checks[name]
    assert ok, f"{name} FAILED: {detail}"


def test_triad_smoke_gate_all_pass():
    """The composite GATE: every cell of the GO/NO-GO matrix must hold for the thesis to survive."""
    checks = _results()
    failed = [n for n, (ok, _d) in checks.items() if not ok]
    assert not failed, f"triad-smoke NO-GO; failed cells: {failed}"


if __name__ == "__main__":
    sys.exit(0 if _SMOKE.main() else 1)
