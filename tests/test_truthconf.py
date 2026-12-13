#!/usr/bin/env python3
"""Unit tests for epistemic_geometry.truthconf (the C3 assembler).

Small, deterministic, PLANTED arrays with known ground truth: the GO case must fire, EACH null
(two-heads-on-one-latent, confidence independent of truth) must return GO False, the money leg must
FAIL CLOSED on an empty confidently-wrong slice, and the gauges must be fit on TRAIN only (no test
leakage). Pure numpy; runnable with pytest or directly.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from epistemic_geometry.truthconf import (assemble_truth_vs_confidence,  # noqa: E402
                                          assemble_truth_vs_confidence_from_cache, TruthConfResult)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _plant(mode, coupling=0.5, n=4000, d=8, amp=1.5, noise=0.4, seed=0):
    """Plant a truth angle in a 2-D subspace and a confidence latent in an ORTHOGONAL direction.

    mode == 'go'        : confidence partially coupled to truth typicality (via the orthogonal
                          score direction) -> a genuine second axis.
    mode == 'two_heads' : confidence := sigmoid(2 cos theta), a PURE function of truth (one latent,
                          two heads) -> no second axis.
    mode == 'rho0'      : confidence independent of truth -> trust residual carries no extra signal.
    Returns (X_tr, X_te, theta_tr, theta_te, c_tr, c_te, atypical_te) on a deterministic 60/40 split.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 3)))          # cols 0,1 = truth plane; col 2 = score
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    typ = 0.5 * (1.0 + np.cos(theta))
    typ_n = (typ - typ.mean()) / (typ.std() + 1e-9)
    eps = rng.standard_normal(n)
    if mode == "go":
        s = coupling * typ_n + np.sqrt(1.0 - coupling ** 2) * eps
        c = _sigmoid(1.2 * s)
    elif mode == "two_heads":
        s = eps
        c = _sigmoid(2.0 * np.cos(theta))
    elif mode == "rho0":
        s = eps
        c = _sigmoid(1.2 * eps)
    else:
        raise ValueError(mode)
    truth_sig = np.stack([np.cos(theta), np.sin(theta)], 1) @ Q[:, :2].T * amp
    score_sig = s[:, None] * Q[:, 2][None, :] * amp
    X = truth_sig + score_sig + noise * rng.standard_normal((n, d))
    atypical = -np.cos(theta)                                  # high (atypical) near theta = pi
    k = int(round(n * 0.6))
    tr = np.arange(k)
    te = np.arange(k, n)
    return X[tr], X[te], theta[tr], theta[te], c[tr], c[te], atypical[te]


def _run(mode, **kw):
    args = _plant(mode)
    return assemble_truth_vs_confidence(*args, n_random_null=50, n_boot=200, seed=0, min_cw=10, **kw)


# --------------------------------------------------------------------------- #
# the GO case fires
# --------------------------------------------------------------------------- #
def test_go_case_fires():
    r = _run("go")
    assert isinstance(r, TruthConfResult)
    assert r.go is True, r.go_reason
    assert r.go_geometry is True, f"geometry should be distinct: {r.go_reason}"
    assert r.go_money is True, f"money should be significant: {r.go_reason}"
    # geometry: observed confidence direction MORE separated from the truth plane than one-latent null
    assert r.ang_obs > r.ang_2h
    assert r.angle_gap_ci[0] > 0.0                             # bootstrap lower CI of the gap > 0
    # money: trust residual beats confidence on the confidently-wrong slice
    assert r.res_paired["delta"] > 0.0
    assert r.res_paired["ci_lo"] > 0.0
    assert r.res_paired["p_one_sided"] < 0.05
    assert r.auroc_r > r.auroc_c
    assert r.n_cw >= 10 and (r.slice_n - r.n_cw) >= 10        # powered


# --------------------------------------------------------------------------- #
# each null returns GO False
# --------------------------------------------------------------------------- #
def test_null_two_heads_on_one_latent_not_go():
    r = _run("two_heads")
    assert r.go is False
    # the KEY control: geometry must FAIL because confidence lives in the truth plane
    assert r.go_geometry is False, f"two-heads geometry wrongly passed: {r.go_reason}"
    assert abs(r.ang_obs - r.ang_2h) < 0.15                   # ang_obs ~= ang_2h
    assert r.go_money is False


def test_null_rho0_independent_not_significant():
    r = _run("rho0")
    assert r.go is False
    # type-I control: trust residual must NOT beat confidence when confidence carries no truth info
    assert r.go_money is False, f"rho0 money wrongly fired: {r.go_reason}"
    delta = r.res_paired["delta"]
    p1 = r.res_paired["p_one_sided"]
    assert (not np.isfinite(p1)) or (p1 >= 0.05) or (delta <= 0.0)


# --------------------------------------------------------------------------- #
# fail closed
# --------------------------------------------------------------------------- #
def test_fail_closed_empty_confidently_wrong_slice():
    """No atypical positives in the slice -> paired DeLong NaN -> money (and GO) False, never True."""
    args = list(_plant("go"))
    args[6] = np.zeros_like(args[6])                          # no atypical cases anywhere
    r = assemble_truth_vs_confidence(*args, n_random_null=20, n_boot=50, seed=0)
    assert r.n_cw == 0
    assert r.go_money is False
    assert r.go is False
    assert not np.isfinite(r.res_paired["p_one_sided"])       # NaN, not a manufactured p=1 or p=0


def test_fail_closed_never_true_on_degenerate_slice():
    """A hi-confidence slice that is all-positive (no negatives) is also unpowered -> not GO."""
    args = list(_plant("go"))
    args[6] = np.ones_like(args[6])                           # everything atypical -> no negatives
    r = assemble_truth_vs_confidence(*args, n_random_null=20, n_boot=50, seed=0)
    assert r.go_money is False
    assert r.go is False


# --------------------------------------------------------------------------- #
# leakage safety: gauges fit on TRAIN only
# --------------------------------------------------------------------------- #
def test_leakage_safety_gauges_fit_on_train_only():
    """The truth plane, the trust model beta and therefore the geometry POINT estimates depend only
    on TRAIN: swapping in an independently drawn TEST set (same TRAIN) must leave ang_obs, ang_2h and
    beta bit-identical. If any test data leaked into a gauge fit, these would move.
    """
    a_train_only = _plant("go", seed=0)
    other = _plant("go", seed=999)                            # a different draw (different test)
    swapped = (a_train_only[0], other[1], a_train_only[2], other[3],
               a_train_only[4], other[5], other[6])
    r1 = assemble_truth_vs_confidence(*a_train_only, n_random_null=20, n_boot=50, seed=0)
    r2 = assemble_truth_vs_confidence(*swapped, n_random_null=20, n_boot=50, seed=0)
    assert r1.ang_obs == pytest.approx(r2.ang_obs, abs=1e-12)
    assert r1.ang_2h == pytest.approx(r2.ang_2h, abs=1e-12)
    assert np.allclose(r1.beta, r2.beta, atol=1e-12)


# --------------------------------------------------------------------------- #
# the random-subspace null is context-only (near-orthogonal by construction)
# --------------------------------------------------------------------------- #
def test_random_null_is_near_orthogonal_context():
    r = _run("go")
    # random high-d subspaces are near pi/2 apart; this is why raw orthogonality is NOT evidence.
    assert r.random_null["mean"] > 1.0
    assert r.random_null["p5"] <= r.random_null["mean"] <= r.random_null["p95"]


def test_as_dict_is_jsonish():
    r = _run("go")
    d = r.as_dict()
    assert d["go"] is True
    assert isinstance(d["beta"], list) and isinstance(d["res_paired"], dict)
    assert set(["ang_obs", "ang_2h", "angle_gap", "go_geometry", "go_money", "go"]).issubset(d)


# --------------------------------------------------------------------------- #
# cache-backed wrapper reads the right columns
# --------------------------------------------------------------------------- #
def test_from_cache_wrapper_reads_columns():
    """`assemble_truth_vs_confidence_from_cache` must read X at a layer and the truth/confidence/
    atypical columns from the meta DataFrame, matching a direct call."""
    import pandas as pd

    X_tr, X_te, th_tr, th_te, c_tr, c_te, atyp_te = _plant("go")

    class _FakeReader:
        def read_single(self, layer, split_tag=None):
            if split_tag == "train":
                meta = pd.DataFrame({"theta": th_tr, "conf": c_tr,
                                     "atyp": -np.cos(th_tr), "cluster_id": np.arange(len(th_tr)) % 10})
                return X_tr, meta
            meta = pd.DataFrame({"theta": th_te, "conf": c_te,
                                 "atyp": atyp_te, "cluster_id": np.arange(len(th_te)) % 10})
            return X_te, meta

    r = assemble_truth_vs_confidence_from_cache(
        _FakeReader(), layer=0, truth_col="theta", confidence_col="conf", atypical_col="atyp",
        n_random_null=20, n_boot=50, seed=0, min_cw=10)
    assert r.go is True, r.go_reason


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
