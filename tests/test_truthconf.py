#!/usr/bin/env python3
"""Unit tests for epistemic_geometry.truthconf (the C3 assembler), hardened edition.

Small, deterministic PLANTED arrays. Confidence = legitimate(truth, in-plane) + unwarranted(u,
out-of-plane); the confidently-wrong label is EXOGENOUS (a function of ``u``, never of the recovered
angle) except where we deliberately test the exogeneity guard. Asserts: the GO case fires; the
two-heads-on-one-latent null fails on geometry AND money; a truth-derived label is REFUSED by the
exogeneity guard; an exogenous-but-unrelated label is not significant (type-I); fail-closed on an
empty/degenerate slice; gauges fit on TRAIN only; the geometry point lies inside its own CI.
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


def _std(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def _plant(mode, n=5000, d=8, amp=1.5, noise=0.4, seed=0):
    """Plant a truth angle in a 2-D subspace and an UNWARRANTED latent ``u`` in an ORTHOGONAL
    direction. Confidence mixes a legitimate (truth) part and the unwarranted part; the exogenous
    confidently-wrong label marks high ``u``.

    mode == 'go'               : confidence = sigmoid(1.5 cos th + 1.3 u); label = high u -> a
                                 genuine out-of-plane trust axis the residual recovers.
    mode == 'two_heads'        : confidence = sigmoid(2 cos th) (NO u) -> one latent, two heads.
    mode == 'type1_unrelated'  : confidence has u, but the label is a random permutation (exogenous
                                 yet unrelated to the residual) -> must not fire.
    mode == 'label_not_exo'    : confidence has u, but the label is derived from the TRUTH angle ->
                                 the exogeneity guard must refuse it.
    Returns (X_tr, X_te, theta_tr, theta_te, c_tr, c_te, atypical_te) on a deterministic 60/40 split.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 3)))          # cols 0,1 = truth plane; col 2 = u dir
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    u = _std(rng.standard_normal(n))                          # unwarranted, ⟂ truth plane
    truth_sig = np.stack([np.cos(theta), np.sin(theta)], 1) @ Q[:, :2].T * amp
    score_sig = u[:, None] * Q[:, 2][None, :] * amp
    X = truth_sig + score_sig + noise * rng.standard_normal((n, d))
    y_over = (u >= np.quantile(u, 0.75)).astype(float)        # exogenous confident errors (high u)

    if mode == "go":
        c, y = _sigmoid(1.5 * np.cos(theta) + 1.3 * u), y_over
    elif mode == "two_heads":
        c, y = _sigmoid(2.0 * np.cos(theta)), y_over
    elif mode == "type1_unrelated":
        c, y = _sigmoid(1.5 * np.cos(theta) + 1.3 * u), rng.permutation(y_over)
    elif mode == "label_not_exo":
        c = _sigmoid(1.5 * np.cos(theta) + 1.3 * u)
        y = (np.cos(theta) <= np.quantile(np.cos(theta), 0.25)).astype(float)
    else:
        raise ValueError(mode)

    k = int(round(n * 0.6))
    tr = np.arange(k)
    te = np.arange(k, n)
    return X[tr], X[te], theta[tr], theta[te], c[tr], c[te], y[te]


def _run(mode, **kw):
    args = _plant(mode)
    return assemble_truth_vs_confidence(*args, n_boot=200, seed=0, min_cw=10, min_auroc=0.60, **kw)


# --------------------------------------------------------------------------- #
# the GO case fires (geometry held-out + de-tilted money)
# --------------------------------------------------------------------------- #
def test_go_case_fires():
    r = _run("go")
    assert isinstance(r, TruthConfResult)
    assert r.go is True, r.go_reason
    assert r.go_geometry is True, f"geometry should be distinct: {r.go_reason}"
    assert r.go_money is True, f"money should be significant: {r.go_reason}"
    assert r.exogenous_ok is True
    # geometry: confidence has held-out out-of-plane structure; point lies INSIDE its own CI
    assert r.rho_perp_ci[0] > 0.0
    assert r.rho_perp_ci[0] <= r.rho_perp <= r.rho_perp_ci[1] + 1e-9
    # money: trust residual clears the absolute bar AND beats the FAIRLY-ORIENTED confidence baseline
    assert r.auroc_r_lo > 0.60
    assert r.auroc_c_fair >= 0.5                               # baseline is fairly oriented
    assert r.auroc_r > r.auroc_c_fair
    assert r.res_paired["ci_lo"] > 0.0
    assert r.n_cw >= 10 and (r.slice_n - r.n_cw) >= 10        # powered


# --------------------------------------------------------------------------- #
# each null returns GO False, each for its designed reason
# --------------------------------------------------------------------------- #
def test_null_two_heads_on_one_latent_not_go():
    r = _run("two_heads")
    assert r.go is False
    # KEY control: no held-out out-of-plane confidence structure -> geometry fails
    assert r.go_geometry is False, f"two-heads geometry wrongly passed: {r.go_reason}"
    assert not (r.rho_perp_ci[0] > 0.0)
    # and the trust residual carries no extra signal -> money fails the absolute bar
    assert r.go_money is False


def test_null_type1_unrelated_label_not_significant():
    r = _run("type1_unrelated")
    assert r.go is False
    assert r.exogenous_ok is True                             # label IS exogenous (just unrelated)
    assert r.go_money is False, f"type-I money wrongly fired: {r.go_reason}"


def test_null_label_not_exogenous_is_refused():
    """A confidently-wrong label derived from the truth coordinate must be REFUSED (else the trust
    residual, which lives in the truth basis, predicts it tautologically)."""
    r = _run("label_not_exo")
    assert r.exogenous_ok is False, f"guard failed to catch a truth-derived label: r2={r.label_angle_r2}"
    assert r.go_money is False
    assert r.go is False


# --------------------------------------------------------------------------- #
# fail closed
# --------------------------------------------------------------------------- #
def test_fail_closed_empty_confidently_wrong_slice():
    """No positives in the slice -> paired DeLong NaN -> money (and GO) False, never True."""
    args = list(_plant("go"))
    args[6] = np.zeros_like(args[6])                          # no confidently-wrong cases anywhere
    r = assemble_truth_vs_confidence(*args, n_boot=50, seed=0)
    assert r.n_cw == 0
    assert r.go_money is False
    assert r.go is False
    assert not np.isfinite(r.res_paired["p_one_sided"])       # NaN, not a manufactured p=1 or p=0


def test_fail_closed_never_true_on_degenerate_slice():
    """An all-positive slice (no negatives) is unpowered -> not GO."""
    args = list(_plant("go"))
    args[6] = np.ones_like(args[6])
    r = assemble_truth_vs_confidence(*args, n_boot=50, seed=0)
    assert r.go_money is False
    assert r.go is False


# --------------------------------------------------------------------------- #
# leakage safety: the TRAIN-fit gauges do not move when the TEST set is swapped
# --------------------------------------------------------------------------- #
def test_leakage_safety_gauges_fit_on_train_only():
    """The truth plane, trust-model beta and the descriptive TRAIN-fit angles depend only on TRAIN:
    swapping in an independently drawn TEST set (same TRAIN) leaves ang_obs, ang_2h and beta
    bit-identical. (rho_perp is a held-out TEST quantity and is EXPECTED to change.)"""
    base = _plant("go", seed=0)
    other = _plant("go", seed=999)
    swapped = (base[0], other[1], base[2], other[3], base[4], other[5], other[6])
    r1 = assemble_truth_vs_confidence(*base, n_boot=50, seed=0)
    r2 = assemble_truth_vs_confidence(*swapped, n_boot=50, seed=0)
    assert r1.ang_obs == pytest.approx(r2.ang_obs, abs=1e-12)
    assert r1.ang_2h == pytest.approx(r2.ang_2h, abs=1e-12)
    assert np.allclose(r1.beta, r2.beta, atol=1e-12)


def test_as_dict_is_jsonish():
    r = _run("go")
    d = r.as_dict()
    assert d["go"] is True
    assert isinstance(d["beta"], list) and isinstance(d["res_paired"], dict)
    assert {"rho_perp", "rho_perp_ci", "go_geometry", "go_money", "go",
            "exogenous_ok", "auroc_r_lo", "auroc_c_fair"}.issubset(d)


# --------------------------------------------------------------------------- #
# cache-backed wrapper reads the right columns
# --------------------------------------------------------------------------- #
def test_from_cache_wrapper_reads_columns():
    """`assemble_truth_vs_confidence_from_cache` reads X at a layer and the truth/confidence/atypical
    columns from the meta DataFrame, matching a direct call; the atypical column is EXOGENOUS."""
    import pandas as pd

    X_tr, X_te, th_tr, th_te, c_tr, c_te, atyp_te = _plant("go")

    class _FakeReader:
        def read_single(self, layer, split_tag=None):
            if split_tag == "train":
                meta = pd.DataFrame({"theta": th_tr, "conf": c_tr,
                                     "cluster_id": np.arange(len(th_tr)) % 10})
                return X_tr, meta
            meta = pd.DataFrame({"theta": th_te, "conf": c_te, "atyp": atyp_te,
                                 "cluster_id": np.arange(len(th_te)) % 10})
            return X_te, meta

    r = assemble_truth_vs_confidence_from_cache(
        _FakeReader(), layer=0, truth_col="theta", confidence_col="conf", atypical_col="atyp",
        n_boot=80, seed=0, min_cw=10)
    assert r.go is True, r.go_reason


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
