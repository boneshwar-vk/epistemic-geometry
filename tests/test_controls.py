#!/usr/bin/env python3
"""Unit tests for epistemic_geometry.controls (pure numpy + pandas; tiny, fast, fully seeded).

Covers the baselines/nulls/lints a GO decision must clear: NuisanceBaseline actually predicts the
nuisance (and nothing when the target is nuisance-free), random_init_adapter destroys the planted
signal, LeakageProbe fires on a leaky split and nulls on a clean one, ValidityFilter's three legs
(with the refold leg raising), cluster_bootstrap gives a sane CI, correct() matches a hand-checked
Holm/BH case, and both M-H1 lints raise on a model-score axis / model-output category.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from epistemic_geometry.data import CacheReader, CacheWriter, TargetSpec  # noqa: E402
from epistemic_geometry.models.synthetic import SyntheticAdapter  # noqa: E402
from epistemic_geometry.probes import localization_atlas  # noqa: E402
from epistemic_geometry.controls import (  # noqa: E402
    NuisanceBaseline, random_init_adapter, LeakageProbe, ValidityFilter,
    cluster_bootstrap, correct,
    assert_no_score_as_split_or_covariate, assert_category_not_model_output,
)


def _build_cache(root, adapter, n_tokens=400, model=None, seed=0):
    model = model or adapter.name
    out = adapter.run({"n_tokens": n_tokens})
    single = adapter.hook_single(out, adapter.layers())
    a, b, c = out.truth["theta1"], out.truth["theta2"], out.scores["synth_score"]
    rows = []
    for i in range(n_tokens):
        rows.append({
            "token_index": i, "auth_resi": i + 1,
            "split_tag": "train" if (i % 5) < 3 else "test",
            "cluster_id": f"c{i % 7}",
            "helix_phase": float(a[i]), "phi": float(a[i]), "psi": float(b[i]),
            f"score__{model}__plddt": float(c[i]),
        })
    w = CacheWriter(root, model, d_single=adapter.d_single, d_pair=None, layers=adapter.layers())
    w.add_chain("A", None, single, None, rows)
    w.finalize("splithash", "codesha")
    return CacheReader(root, model)


# --------------------------------------------------------------------------- #
# NuisanceBaseline
# --------------------------------------------------------------------------- #
def test_nuisance_baseline_predicts_the_nuisance():
    rng = np.random.default_rng(0)
    N = 300
    meta = pd.DataFrame({
        "token_index": np.arange(N),
        "chain_id": ["A"] * N,
        "cluster_id": [f"c{i % 5}" for i in range(N)],
    })
    tr = (np.arange(N) % 4) < 3
    te = ~tr
    # a target that IS a nuisance (a function of residue position) is decoded well by the baseline
    y_nuis = meta["token_index"].to_numpy() / N + 0.02 * rng.standard_normal(N)
    nb = NuisanceBaseline(isometry="none").fit(meta[tr].reset_index(drop=True), y_nuis[tr], seed=0)
    assert nb.score(meta[te].reset_index(drop=True), y_nuis[te]) > 0.8
    # a target INDEPENDENT of every nuisance covariate is not decodable from nuisance (~0 held-out)
    y_free = rng.standard_normal(N)
    nb2 = NuisanceBaseline(isometry="none").fit(meta[tr].reset_index(drop=True), y_free[tr], seed=0)
    assert nb2.score(meta[te].reset_index(drop=True), y_free[te]) < 0.2


def test_nuisance_baseline_excludes_the_model_score_target():
    # when the TARGET is itself a model-score column, the baseline must NOT read it as a
    # self-confidence nuisance feature (that would let it trivially predict the target from itself).
    rng = np.random.default_rng(1)
    N = 200
    col = "score__m__plddt"
    meta = pd.DataFrame({
        "token_index": np.arange(N), "chain_id": ["A"] * N,
        "cluster_id": [f"c{i % 4}" for i in range(N)],
        col: rng.standard_normal(N),           # independent of position/cluster
    })
    y = meta[col].to_numpy()
    tr = (np.arange(N) % 4) < 3
    te = ~tr
    nb = NuisanceBaseline(isometry="monotone", exclude=(col,)).fit(
        meta[tr].reset_index(drop=True), y[tr], seed=0)
    # excluded -> the baseline cannot reconstruct the target from itself
    assert nb.score(meta[te].reset_index(drop=True), y[te]) < 0.2


# --------------------------------------------------------------------------- #
# random_init_adapter
# --------------------------------------------------------------------------- #
def test_random_init_adapter_destroys_the_planted_signal():
    ad = SyntheticAdapter(n_layers=5, d_single=16, truth_layer=3, score_layer=1,
                          seed=0, noise=0.4, name="base")
    ri = random_init_adapter(ad)
    # same architecture, reinitialised (signal-free) weights
    assert ri.n_layers == ad.n_layers and ri.d_single == ad.d_single
    assert ri.truth_layer == ad.truth_layer and ri.score_layer == ad.score_layer
    assert ri.truth_amp == 0.0 and ri.score_amp == 0.0
    assert ri.name.endswith("_randinit")

    # a circular atlas over the random-init cache must find NO decodable truth -> greyed, no GO
    with tempfile.TemporaryDirectory() as root:
        r = _build_cache(root, ri, n_tokens=400, model="randinit")
        atlas = localization_atlas(
            r, TargetSpec("helix_phase", "real", "residue", "circle"),
            layers=r.layers(), nulls=12, seed=0)
        assert all(res.greyed for res in atlas.values())
        assert all(res.go is False for res in atlas.values())

    # a non-synthetic adapter has no weight-free reinit path
    class _Dummy:
        pass
    try:
        random_init_adapter(_Dummy())
        assert False, "expected NotImplementedError for a non-synthetic adapter"
    except NotImplementedError:
        pass


# --------------------------------------------------------------------------- #
# LeakageProbe
# --------------------------------------------------------------------------- #
def test_leakage_probe_fires_on_leaky_split_and_nulls_on_clean():
    rng = np.random.default_rng(2)
    m = np.r_[np.zeros(160), np.ones(160)]
    # leaky: the target carries the split (post-cutoff era has systematically larger target)
    y_leak = 2.0 * m + rng.standard_normal(320)
    assert LeakageProbe().leakage_auroc(y_leak, m, seed=0) > 0.8
    # clean: the target is independent of split membership -> AUROC ~ 0.5
    y_clean = rng.standard_normal(320)
    assert abs(LeakageProbe().leakage_auroc(y_clean, m, seed=0) - 0.5) < 0.12


# --------------------------------------------------------------------------- #
# ValidityFilter (3-leg; refold leg raises)
# --------------------------------------------------------------------------- #
def test_validity_filter_three_legs():
    rng = np.random.default_rng(3)
    Xtr = rng.standard_normal((400, 8))
    Xte = np.r_[rng.standard_normal((6, 8)), 25.0 + rng.standard_normal((6, 8))]  # typical then OOD
    vf = ValidityFilter().fit_typicality(Xtr)
    typ = vf.typicality(Xte)
    assert typ[:6].all() and not typ[6:].any()          # leg 1: typical vs out-of-distribution
    # leg 2: pLDDT / pTM thresholds
    ok = vf.confidence_ok(plddt=np.array([80.0, 60.0]), ptm=np.array([0.6, 0.6]))
    assert ok.tolist() == [True, False]
    # combined legs 1 & 2 does not run leg 3
    combined = vf.valid(Xte, plddt=np.r_[np.full(6, 90.0), np.full(6, 90.0)])
    assert combined[:6].all() and not combined[6:].any()
    # leg 3 (clash + ProteinMPNN refold) is a stub and must raise, naming the dependency
    try:
        vf.refold_ok()
        assert False, "expected NotImplementedError from the refold leg"
    except NotImplementedError as e:
        assert "proteinmpnn" in str(e).lower()


# --------------------------------------------------------------------------- #
# cluster_bootstrap
# --------------------------------------------------------------------------- #
def test_cluster_bootstrap_ci_is_sane():
    rng = np.random.default_rng(4)
    n_clusters, per = 40, 5
    clusters = np.repeat(np.arange(n_clusters), per)
    true_mean = 5.0
    vals = true_mean + rng.standard_normal(n_clusters * per)
    ci = cluster_bootstrap(lambda idx: float(vals[idx].mean()), clusters, seed=0, B=400)
    assert ci.lo < ci.estimate < ci.hi                  # the CI brackets the point estimate
    assert ci.hi - ci.lo > 0 and ci.se > 0
    assert ci.lo < true_mean < ci.hi                    # and the true mean
    assert tuple(ci) == (ci.lo, ci.hi)                  # iterates as (lo, hi)
    # determinism
    ci2 = cluster_bootstrap(lambda idx: float(vals[idx].mean()), clusters, seed=0, B=400)
    assert (ci.lo, ci.hi) == (ci2.lo, ci2.hi)


# --------------------------------------------------------------------------- #
# correct(): hand-checked Holm / BH
# --------------------------------------------------------------------------- #
def test_correct_matches_hand_checked_holm_and_bh():
    p = [0.01, 0.04, 0.03]            # n = 3
    # Holm: sorted 0.01,0.03,0.04 with multipliers 3,2,1 -> 0.03,0.06,0.04;
    #       running-max monotone -> 0.03,0.06,0.06; mapped back to input order.
    holm = correct(p, method="holm")
    assert np.allclose(holm, [0.03, 0.06, 0.06])
    # BH: q = p*n/i on sorted -> 0.03, 0.045, 0.04; cumulative-min from the top -> 0.03,0.04,0.04;
    #     mapped back to input order.
    bh = correct(p, method="bh")
    assert np.allclose(bh, [0.03, 0.04, 0.04])
    # adjusted p-values never decrease below the raw and are clipped to 1
    big = correct([0.6, 0.7, 0.8], method="holm")
    assert np.all(big <= 1.0) and np.all(big >= np.array([0.6, 0.7, 0.8]) - 1e-12)
    try:
        correct([0.1], method="bonferroni")
        assert False, "expected ValueError for an unknown method"
    except ValueError:
        pass


# --------------------------------------------------------------------------- #
# M-H1 lints
# --------------------------------------------------------------------------- #
def test_lints_reject_model_score_axis_and_model_output_category():
    # a model score may never be a split / cluster axis
    for cfg in ({"cluster_field": "plddt"},
                {"split": "score__boltz2__ptm"},
                {"covariates": ["n_eff", "score__boltz2__plddt"]},
                {"nuisance": ["struct_entropy"]}):
        try:
            assert_no_score_as_split_or_covariate(cfg)
            assert False, f"expected ValueError for {cfg}"
        except ValueError as e:
            assert "model score" in str(e).lower() or "model-score" in str(e).lower()
    # a clean config passes (returns None)
    assert assert_no_score_as_split_or_covariate(
        {"covariates": ["n_eff"], "cluster_field": "cluster_id", "facets": ["cath_class"]}) is None

    # categories/facets must come from annotation, never a model output
    for cfg in ({"categories": ["plddt"]},
                {"facets": ["score__esm3__struct_entropy"]},
                {"strata": ["iptm"]}):
        try:
            assert_category_not_model_output(cfg)
            assert False, f"expected ValueError for {cfg}"
        except ValueError as e:
            assert "model output" in str(e).lower() or "annotation" in str(e).lower()
    assert assert_category_not_model_output({"categories": ["cath_class"], "facets": ["region"]}) is None


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
