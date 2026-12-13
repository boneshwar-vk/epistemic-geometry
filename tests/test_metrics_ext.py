#!/usr/bin/env python3
"""Unit tests for the §7 metrics additions (pure numpy; tiny, fast, fully seeded)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from epistemic_geometry import metrics  # noqa: E402


def test_toroidal_corr_clean_planted_torus():
    rng = np.random.default_rng(0)
    t1 = rng.uniform(0, 2 * np.pi, 2000)
    t2 = rng.uniform(0, 2 * np.pi, 2000)
    true2 = np.c_[t1, t2]
    # per-factor O(2) isometry (reflect factor 0, rotate factor 1) + tiny noise
    hat2 = np.c_[-t1 + 0.7, t2 + 1.3] + 0.02 * rng.standard_normal((2000, 2))
    assert metrics.toroidal_corr(true2, hat2) > 0.98
    # a swap of the two factors must still align to ~1
    hat_swapped = np.c_[t2 + 0.4, -t1 + 2.0] + 0.02 * rng.standard_normal((2000, 2))
    assert metrics.toroidal_corr(true2, hat_swapped) > 0.98
    # independent angles -> no toroidal agreement
    rnd = rng.uniform(0, 2 * np.pi, (2000, 2))
    assert metrics.toroidal_corr(true2, rnd) < 0.3


def test_depth_star_monotonic_and_robust():
    L = 10
    layers = np.arange(L)
    early = {int(l): float(np.exp(-((l - 2) ** 2) / 2.0)) for l in layers}
    late = {int(l): float(np.exp(-((l - 7) ** 2) / 2.0)) for l in layers}
    assert metrics.depth_star(late, L) > metrics.depth_star(early, L)
    # peak location sets the fractional depth (~2/9 and ~7/9)
    assert abs(metrics.depth_star(early, L) - 2 / 9) < 0.08
    assert abs(metrics.depth_star(late, L) - 7 / 9) < 0.08
    # robust to a single noisy layer: a lone spike far from the true peak must not win
    rng = np.random.default_rng(1)
    noisy = dict(late)
    noisy[0] = noisy[7] - 0.05  # near-peak distractor at a shallow layer
    for l in layers:
        noisy[int(l)] += 0.01 * rng.standard_normal()
    assert metrics.depth_star(noisy, L) > 0.5


def test_delta_ell_recovers_planted_sign():
    L = 8
    layers = np.arange(L)
    # truth decodability peaks EARLY (layer 2), model confidence peaks LATE (layer 6)
    truth = {int(l): float(np.exp(-((l - 2) ** 2) / 2.0)) for l in layers}
    score = {int(l): float(np.exp(-((l - 6) ** 2) / 2.0)) for l in layers}
    assert metrics.delta_ell(truth, score, L) < 0           # truth shallower than confidence
    assert metrics.delta_ell(score, truth, L) > 0           # symmetric opposite
    assert abs(metrics.delta_ell(truth, truth, L)) < 1e-9    # identical -> zero


def test_delong_ci_brackets_separable_auroc():
    rng = np.random.default_rng(2)
    labels = np.r_[np.ones(120), np.zeros(120)].astype(int)
    scores = np.r_[rng.normal(2.0, 1.0, 120), rng.normal(0.0, 1.0, 120)]
    auc, lo, hi = metrics.delong_ci(scores, labels)
    assert lo <= auc <= hi
    assert auc > 0.9 and 0.0 <= lo <= hi <= 1.0
    # DeLong point estimate must equal the rank-based auroc
    assert abs(auc - metrics.auroc(scores, labels)) < 1e-6
    # empty class -> safe default
    assert metrics.delong_ci(scores, np.ones(240, dtype=int)) == (0.5, 0.0, 1.0)


def test_delong_ci_variance_matches_bootstrap_reference():
    # Item 5 reference check: the DeLong analytic SE must agree with an INDEPENDENT bootstrap
    # SE (different method) on a representative sample, locking the variance against refactors.
    rng = np.random.default_rng(7)
    m, n = 120, 100
    pos = rng.normal(1.3, 1.0, m)
    neg = rng.normal(0.0, 1.0, n)
    scores = np.r_[pos, neg]
    labels = np.r_[np.ones(m), np.zeros(n)].astype(int)
    auc, lo, hi = metrics.delong_ci(scores, labels)
    z = metrics._norm_ppf(0.975)
    delong_se = (hi - lo) / (2.0 * z)
    # stratified (per-class) bootstrap SE of the AUC
    boot = []
    for b in range(400):
        rb = np.random.default_rng(1000 + b)
        ps = pos[rb.integers(0, m, m)]
        ng = neg[rb.integers(0, n, n)]
        boot.append(metrics.auroc(np.r_[ps, ng], labels))
    boot_se = float(np.std(boot, ddof=1))
    assert abs(delong_se - boot_se) / boot_se < 0.25        # two methods agree within 25%
    assert abs(auc - metrics.auroc(scores, labels)) < 1e-9  # point estimate consistent


def test_principal_angles_and_random_null():
    rng = np.random.default_rng(3)
    d = 12
    U = rng.standard_normal((d, 3))
    # identical subspace -> all principal angles ~0
    ang_same = metrics.principal_angles(U, U.copy())
    assert np.all(ang_same < 1e-6)
    # a subspace sharing one direction has a near-zero smallest angle
    V = np.c_[U[:, 0], rng.standard_normal((d, 2))]
    ang_shared = metrics.principal_angles(U, V)
    assert ang_shared[0] < 1e-6
    # the identical-subspace overlap is far below the random-subspace null
    null = metrics.principal_angles_random_null(d, 3, 3, seed=4, n_samples=100)
    assert ang_same.max() < null[:, 0].mean()


def test_wrap_closure_closed_vs_open():
    t = np.linspace(0, 2 * np.pi, 64)              # endpoint at 2*pi included
    closed = np.cos(t)                              # returns to baseline
    assert metrics.wrap_closure(closed) < 0.05
    ramp = t.copy()                                 # does not close
    assert metrics.wrap_closure(ramp) > 0.5


def test_betti_circle_vs_cluster():
    rng = np.random.default_rng(5)
    th = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    circle = np.c_[np.cos(th), np.sin(th)] + 0.02 * rng.standard_normal((80, 2))
    blob = rng.standard_normal((80, 2))
    b_circle = metrics.betti(circle, maxdim=2)
    b_blob = metrics.betti(blob, maxdim=2)
    assert b_circle[0] == 1 and b_circle[1] == 1      # one loop
    assert b_blob[1] == 0                             # no loop in a gaussian blob


def test_depth_star_flat_degenerate_is_neutral_not_shallow():
    # A flat / degenerate decodability curve has NO localized peak. The OLD argmax estimator
    # returned the FIRST index on a tie -> depth 0.0 (shallowest), a systematic thumb toward
    # delta_ell < 0 (the headline direction). It must now return the neutral midpoint 0.5.
    L = 10
    assert metrics.depth_star({l: 0.5 for l in range(L)}, L) == 0.5      # flat non-decodable
    assert metrics.depth_star({l: 1.0 for l in range(L)}, L) == 0.5      # decodable EVERYWHERE
    assert metrics.depth_star({l: -0.02 for l in range(L)}, L) == 0.5    # flat ~0 R2 (any level)
    # delta_ell must no longer be slammed to a strong-negative value by a flat truth curve.
    flat = {l: 0.5 for l in range(8)}
    late = {l: float(np.exp(-((l - 6) ** 2) / 2.0)) for l in range(8)}
    assert metrics.delta_ell(flat, late, 8) > -0.6                       # was ~-0.88 under argmax
    # and a flat truth is caught by the prominence degeneracy flag so the cell can be greyed
    assert metrics.peak_prominence(flat) < 0.05
    assert metrics.peak_prominence(late) > 0.5


def test_depth_star_is_commitment_onset_not_peak_or_plateau_mean():
    # depth* is the COMMITMENT (saturation-onset) depth -- the earliest depth where decodability
    # reaches ~90% of its asymptote -- NOT the argmax peak and NOT the plateau midpoint. This is
    # the keystone fix (review A#1 / C-R4): the old argmax+plateau-mean estimator read LATE for
    # any rising-then-saturating curve and so manufactured delta_ell < 0 from curve SHAPE.

    # (a) A curve that SATURATES EARLY then plateaus high to the end: commitment is EARLY, even
    #     though the argmax sits at the far plateau. The old estimator returned ~1.0 here; onset
    #     must be shallow.
    early_sat = {0: 0.05, 1: 0.55, 2: 0.95, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0, 7: 1.0, 8: 1.0}
    assert metrics.depth_star(early_sat, 9) < 0.35          # commits at the rise, not the plateau

    # (b) A sharp peak that only rises LATE commits LATE -- the estimator still orders onsets.
    late_sat = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.05, 4: 0.2, 5: 0.6, 6: 0.95, 7: 1.0, 8: 1.0}
    assert metrics.depth_star(late_sat, 9) > 0.6
    assert metrics.depth_star(early_sat, 9) < metrics.depth_star(late_sat, 9)

    # (c) A rise to a flat TOP-plateau reads the RISE, not the plateau midpoint (~0.5) or end.
    plateau = {0: 0.0, 1: 0.3, 2: 0.7, 3: 1.0, 4: 1.0, 5: 1.0, 6: 0.7, 7: 0.3, 8: 0.0}
    d_plateau = metrics.depth_star(plateau, 9)
    assert 0.25 < d_plateau < 0.45                          # the rise (~0.37), not 0.5

    # (d) A symmetric bimodal commits at the FIRST reach of near-max, not the midpoint.
    bimodal = {0: 0.0, 1: 0.5, 2: 1.0, 3: 0.5, 4: 0.0, 5: 0.5, 6: 1.0, 7: 0.5, 8: 0.0}
    assert metrics.depth_star(bimodal, 9) < 0.35            # first peak (~0.22), not 0.5


def _depth_star_flat_kernel(by_layer, L):
    """Reference estimator with a FLAT 3-point kernel + the same flat/tie handling: used only
    to prove the reported sign of delta_ell does NOT depend on the smoothing-kernel weights."""
    layers = np.array(sorted(by_layer), float)
    vals = np.array([by_layer[int(k)] for k in layers], float)
    n = len(vals)
    if n == 1:
        return float(np.clip(layers[0] / max(L - 1, 1), 0, 1))
    pad = np.r_[vals[0], vals, vals[-1]]
    sm = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
    vmax = float(sm.max()); spread = vmax - float(sm.min())
    if spread <= 0:
        return 0.5
    near = np.where(sm >= vmax - (1e-9 + 1e-3 * spread))[0]
    pk = float(near.mean()) if near.size > 1 else float(np.argmax(sm))
    return float(np.clip(np.interp(pk, np.arange(n, dtype=float), layers) / max(L - 1, 1), 0, 1))


def test_depth_star_sign_is_kernel_invariant_on_few_layers():
    # The builder swapped to a center-weighted kernel because a flat kernel "flipped the sign"
    # on few-layer data. That must have been a flat/tie artifact, not a real kernel dependence:
    # with explicit flat/tie handling the SIGN of delta_ell for clearly-separated planted peaks
    # must agree between the two kernels (and recover the planted sign) on L in {3,4,5,6}.
    rng = np.random.default_rng(0)
    for _ in range(400):
        L = int(rng.integers(3, 7))
        a, b = 0, L - 1                       # maximally separated early vs late peaks
        truth = {int(l): float(np.exp(-((l - a) ** 2) / 1.2)) + 0.02 * rng.standard_normal() for l in range(L)}
        score = {int(l): float(np.exp(-((l - b) ** 2) / 1.2)) + 0.02 * rng.standard_normal() for l in range(L)}
        de_center = metrics.delta_ell(truth, score, L)
        de_flat = _depth_star_flat_kernel(truth, L) - _depth_star_flat_kernel(score, L)
        assert de_center < 0 and de_flat < 0            # both recover the planted (truth-earlier) sign
        assert np.sign(de_center) == np.sign(de_flat)   # sign is not a kernel artifact


def test_depth_star_fractional_depth_noncontiguous_layers():
    # Operates in FRACTIONAL depth even when only a subset of layers is cached.
    bl = {10: 0.1, 20: 0.95, 30: 0.2}       # peak at raw layer 20 of a 48-layer model
    ds = metrics.depth_star(bl, 48)
    assert 0.0 <= ds <= 1.0
    assert abs(ds - 20 / 47) < 0.06


def test_circular_corr_split_is_unbiased_and_leakage_safe():
    # Under the null (hat independent of truth) the TRAIN-fit/TEST-score form must sit near 0
    # for small N, where the fit+score-on-same form inflates toward the +-0.15 GO margin.
    same, split = [], []
    for s in range(300):
        rng = np.random.default_rng(s)
        a_tr, b_tr = rng.uniform(0, 2 * np.pi, 40), rng.uniform(0, 2 * np.pi, 40)
        a_te, b_te = rng.uniform(0, 2 * np.pi, 40), rng.uniform(0, 2 * np.pi, 40)
        same.append(metrics.circular_corr_up_to_isometry(a_te, b_te))
        split.append(metrics.circular_corr_up_to_isometry_split(a_tr, b_tr, a_te, b_te))
    assert abs(np.mean(split)) < 0.03                         # unbiased
    assert np.mean(np.abs(same)) > 1.6 * np.mean(np.abs(split))  # fit+score-same is inflated
    # Shuffle leakage: a genuinely aligned recovery survives train-fit/test-score, but
    # shuffling the TEST truth labels must collapse it (the gauge cannot re-fish from test).
    rng = np.random.default_rng(1)
    th = rng.uniform(0, 2 * np.pi, 400)
    hat = -th + 0.6 + 0.05 * rng.standard_normal(400)          # true up-to-isometry copy
    real = metrics.circular_corr_up_to_isometry_split(th[:250], hat[:250], th[250:], hat[250:])
    shuffled = metrics.circular_corr_up_to_isometry_split(
        th[:250], hat[:250], th[250:][rng.permutation(150)], hat[250:])
    assert real > 0.95 and abs(shuffled) < 0.2


def test_toroidal_corr_split_aligns_and_nulls():
    rng = np.random.default_rng(2)
    t1 = rng.uniform(0, 2 * np.pi, 600); t2 = rng.uniform(0, 2 * np.pi, 600)
    true2 = np.c_[t1, t2]
    hat2 = np.c_[-t1 + 0.7, t2 + 1.3] + 0.03 * rng.standard_normal((600, 2))   # per-factor O(2)
    sc = metrics.toroidal_corr_split(true2[:400], hat2[:400], true2[400:], hat2[400:])
    assert sc > 0.95
    # swap recovered on train, scored on test
    hsw = np.c_[t2 + 0.4, -t1 + 2.0] + 0.03 * rng.standard_normal((600, 2))
    assert metrics.toroidal_corr_split(true2[:400], hsw[:400], true2[400:], hsw[400:]) > 0.95
    # null: independent angles -> ~0 on test
    rnd = rng.uniform(0, 2 * np.pi, (600, 2))
    assert metrics.toroidal_corr_split(true2[:400], rnd[:400], true2[400:], rnd[400:]) < 0.2


def test_betti_does_not_overclaim_torus():
    # betti is a coarse circle/blob heuristic. It must read a clean circle as (1, 1, 0) and
    # NOT invent a cavity (b2) on it, and may detect a torus ONLY when the factors are
    # variance-separated (distinct radii) -- an equal-radius torus is allowed to MISS.
    rng = np.random.default_rng(3)
    th = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    circle = np.c_[np.cos(th), np.sin(th)] + 0.02 * rng.standard_normal((80, 2))
    assert metrics.betti(circle, maxdim=2) == (1, 1, 0)      # no false b2 on a single loop
    t1 = np.linspace(0, 2 * np.pi, 40, endpoint=False); t2 = t1.copy()
    T1, T2 = np.meshgrid(t1, t2)
    tor = np.c_[np.cos(T1).ravel(), np.sin(T1).ravel(),
                0.45 * np.cos(T2).ravel(), 0.45 * np.sin(T2).ravel()]   # distinct radii
    b = metrics.betti(tor, maxdim=2)
    assert b[1] >= 1                                         # the honest, documented case


def test_delong_test_paired_aucs_match_independent_auroc():
    # The paired statistic's point AUCs must equal the independent rank-based auroc() for
    # BOTH predictors, exactly (shared midrank bookkeeping, not a separate estimator).
    rng = np.random.default_rng(101)
    N = 200
    labels = (rng.random(N) < 0.5).astype(int)
    a = rng.normal(0.4, 1.0, N)
    b = rng.normal(0.0, 1.0, N)
    r = metrics.delong_test_paired(a, b, labels)
    assert abs(r["auroc_a"] - metrics.auroc(a, labels)) < 1e-9
    assert abs(r["auroc_b"] - metrics.auroc(b, labels)) < 1e-9
    assert abs(r["delta"] - (r["auroc_a"] - r["auroc_b"])) < 1e-12
    assert r["m"] == int((labels == 1).sum()) and r["n"] == int((labels == 0).sum())


def test_delong_test_paired_dominant_candidate_is_significant():
    # A candidate that separates the classes well vs a near-chance baseline, on the SAME cases.
    rng = np.random.default_rng(202)
    m = n = 60
    a = np.r_[rng.normal(3.0, 1.0, m), rng.normal(0.0, 1.0, n)]     # strong separator
    b = rng.normal(0.0, 1.0, m + n)                                  # near chance
    labels = np.r_[np.ones(m), np.zeros(n)].astype(int)
    r = metrics.delong_test_paired(a, b, labels)
    assert r["delta"] > 0.0
    assert r["ci_lo"] > 0.0
    assert r["p_one_sided"] < 0.01
    # one-sided and two-sided are consistent for a positive, strongly-significant delta
    assert r["p_two_sided"] <= 2.0 * r["p_one_sided"] + 1e-12


def test_delong_test_paired_identical_predictors_are_nan_not_zero():
    # Identical predictors -> delta exactly 0, variance exactly 0. The guard must emit NaN
    # (never p=0.0 manufacturing significance, never p=1.0), so the GO gate fails closed.
    rng = np.random.default_rng(303)
    labels = (rng.random(120) < 0.5).astype(int)
    a = rng.normal(0.0, 1.0, 120)
    r = metrics.delong_test_paired(a, a.copy(), labels)
    assert r["delta"] == 0.0
    assert r["se"] == 0.0
    for k in ("z", "p_one_sided", "p_two_sided", "ci_lo", "ci_hi"):
        assert np.isnan(r[k]), k
    # same cases, scores_a passed twice literally
    r2 = metrics.delong_test_paired(a, a, labels)
    assert r2["se"] == 0.0 and np.isnan(r2["p_one_sided"])


def test_delong_test_paired_degenerate_single_class_and_shape_guard():
    rng = np.random.default_rng(404)
    a = rng.normal(size=50)
    b = rng.normal(size=50)
    for labels in (np.ones(50, dtype=int), np.zeros(50, dtype=int)):   # m==0 then n==0 branch
        r = metrics.delong_test_paired(a, b, labels)                   # must not raise
        assert r["auroc_a"] == 0.5 and r["auroc_b"] == 0.5
        assert r["delta"] == 0.0 and r["se"] == 0.0
        for k in ("z", "p_one_sided", "p_two_sided", "ci_lo", "ci_hi"):
            assert np.isnan(r[k]), k
    rfull = metrics.delong_test_paired(a, b, np.ones(50, dtype=int))
    assert rfull["m"] == 50 and rfull["n"] == 0
    # shape mismatch must raise ValueError (never silently truncate)
    with pytest.raises(ValueError):
        metrics.delong_test_paired(a, b, np.r_[np.ones(25), np.zeros(26)].astype(int))
    with pytest.raises(ValueError):
        metrics.delong_test_paired(a, b[:49], np.r_[np.ones(25), np.zeros(25)].astype(int))


def test_delong_test_paired_se_matches_paired_bootstrap():
    # EXPERT CHECK: the analytic DeLong SE of the AUC DIFFERENCE (which includes the cross
    # term -2*cov[0,1]) must match an independent paired, case-level bootstrap SE. A common
    # bug drops the correlation and overstates the SE; that bug fails this test.
    SEED = 424242
    rng = np.random.default_rng(SEED)
    m = n = 120
    tpos = rng.normal(0.8, 1.0, m)           # shared latent ranking per case...
    tneg = rng.normal(0.0, 1.0, n)
    latent = np.r_[tpos, tneg]
    labels = np.r_[np.ones(m), np.zeros(n)].astype(int)
    a = latent + 0.6 * rng.normal(size=m + n)   # two noisy-but-related predictors on SAME cases
    b = latent + 0.6 * rng.normal(size=m + n)
    r = metrics.delong_test_paired(a, b, labels)

    N = m + n
    B = 2500
    rb = np.random.default_rng(777)
    boot = np.empty(B, dtype=float)
    for i in range(B):
        s = rb.integers(0, N, N)             # resample CASES (keeps a_i, b_i, label_i together)
        boot[i] = metrics.auroc(a[s], labels[s]) - metrics.auroc(b[s], labels[s])
    boot_se = float(np.std(boot, ddof=1))
    rel = abs(r["se"] - boot_se) / boot_se
    assert rel < 0.15, f"analytic se {r['se']:.5f} vs bootstrap se {boot_se:.5f} (rel {rel:.3f})"


def test_delong_test_paired_correlation_reduces_variance():
    # Positively-correlated predictors on shared cases: the cross term must be POSITIVE and
    # the difference variance must be STRICTLY below the independent-sum approximation
    # cov[0,0]+cov[1,1]. This is why the paired test is more powerful than comparing two
    # independent single-ROC CIs (which implicitly assume cov[0,1]==0).
    rng = np.random.default_rng(555)
    m = n = 150
    latent = np.r_[rng.normal(0.9, 1.0, m), rng.normal(0.0, 1.0, n)]
    labels = np.r_[np.ones(m), np.zeros(n)].astype(int)
    a = latent + 0.5 * rng.normal(size=m + n)
    b = latent + 0.5 * rng.normal(size=m + n)
    r = metrics.delong_test_paired(a, b, labels)

    auc_a, v10a, v01a, mm, nn = metrics._delong_components(a, labels)
    auc_b, v10b, v01b, _, _ = metrics._delong_components(b, labels)
    S10 = np.cov(np.vstack([v10a, v10b]), ddof=1)
    S01 = np.cov(np.vstack([v01a, v01b]), ddof=1)
    cov = S10 / mm + S01 / nn
    var_delta = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    assert cov[0, 1] > 0.0                                   # predictors positively correlated
    assert var_delta < cov[0, 0] + cov[1, 1]                 # correlation shrinks the variance
    assert abs(r["se"] ** 2 - var_delta) < 1e-12             # reported se^2 IS this var_delta


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
