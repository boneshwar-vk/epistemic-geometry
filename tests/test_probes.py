#!/usr/bin/env python3
"""Unit tests for epistemic_geometry.probes (pure numpy; tiny, fast, fully seeded).

Drives the probes on a tiny SyntheticAdapter -> CacheWriter cache. Asserts the critical
correctness contract: CircularProbe scores held-out identity through the SPLIT scorer (and nulls
on shuffled labels), and localization_atlas peaks at the planted truth_layer, greys out a flat /
non-decodable target (no headline depth), and wires the "beat nuisance + random-init by >= 0.15"
GO rule into each result.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from epistemic_geometry.data import CacheReader, CacheWriter, TargetSpec  # noqa: E402
from epistemic_geometry.models.synthetic import SyntheticAdapter  # noqa: E402
from epistemic_geometry.probes import (  # noqa: E402
    CircularProbe, ConfidenceProbe, MLPProbe, RidgeProbe, ProbeResult,
    localization_atlas, decide_go, GO_MARGIN,
)


# --------------------------------------------------------------------------- #
# synthetic cache builder (SyntheticAdapter -> real CacheWriter)
# --------------------------------------------------------------------------- #
def _build_cache(root, adapter, n_tokens=400, model=None, seed=0):
    """Write one SyntheticAdapter run through the real CacheWriter with planted truth columns.

    Rows are split train/test (3:2) and carry the planted circle angle (helix_phase), the torus
    pair (phi, psi), a non-periodic real column (rel_sasa), the model score (score__<model>__plddt),
    and an independent flat/non-decodable column (flat_noise).
    """
    model = model or adapter.name
    out = adapter.run({"n_tokens": n_tokens})
    single = adapter.hook_single(out, adapter.layers())
    a = out.truth["theta1"]
    b = out.truth["theta2"]
    c = out.scores["synth_score"]
    flat = np.random.default_rng(seed + 12345).standard_normal(n_tokens)
    rows = []
    for i in range(n_tokens):
        rows.append({
            "token_index": i, "auth_resi": i + 1,
            "split_tag": "train" if (i % 5) < 3 else "test",
            "cluster_id": f"c{i % 7}",
            "helix_phase": float(a[i]),
            "phi": float(a[i]), "psi": float(b[i]),
            "rel_sasa": float(0.5 + 0.3 * np.sin(a[i])),
            "flat_noise": float(flat[i]),
            f"score__{model}__plddt": float(c[i]),
        })
    w = CacheWriter(root, model, d_single=adapter.d_single, d_pair=None, layers=adapter.layers())
    w.add_chain("A", None, single, None, rows)
    w.finalize("splithash", "codesha")
    return CacheReader(root, model)


def _planted_circle(rng, N, d, noise=0.05):
    th = rng.uniform(0, 2 * np.pi, N)
    u, v = rng.standard_normal(d), rng.standard_normal(d)
    X = np.outer(np.cos(th), u) + np.outer(np.sin(th), v) + noise * rng.standard_normal((N, d))
    return th, X


# --------------------------------------------------------------------------- #
# CircularProbe: held-out identity via the SPLIT scorer, nulls on shuffled labels
# --------------------------------------------------------------------------- #
def test_circular_probe_recovers_circle_and_nulls_on_shuffle():
    rng = np.random.default_rng(0)
    th, X = _planted_circle(rng, 500, 24)
    Xtr, Xte, ytr, yte = X[:320], X[320:], th[:320], th[320:]
    cp = CircularProbe(isometry="circle").fit(Xtr, ytr, seed=0)
    # genuine held-out identity (gauge fit on TRAIN, scored on TEST) ~ 1
    assert cp.score(Xte, yte) > 0.95
    # the SPLIT scorer cannot fish an alignment: shuffling the TEST labels collapses it to ~0
    shuffled = yte[rng.permutation(len(yte))]
    assert abs(cp.score(Xte, shuffled)) < 0.2
    # and a probe fit on structureless noise cannot manufacture an identity vs real angles
    Xn = rng.standard_normal((500, 24))
    nb = CircularProbe(isometry="circle").fit(Xn[:320], th[:320], seed=0)
    assert abs(nb.score(Xn[320:], th[320:])) < 0.3


def test_circular_probe_torus_recovers_two_angles():
    rng = np.random.default_rng(1)
    M, d = 600, 20
    t1 = rng.uniform(0, 2 * np.pi, M)
    t2 = rng.uniform(0, 2 * np.pi, M)
    bas = [rng.standard_normal(d) for _ in range(4)]
    X = (np.outer(np.cos(t1), bas[0]) + np.outer(np.sin(t1), bas[1])
         + np.outer(np.cos(t2), bas[2]) + np.outer(np.sin(t2), bas[3])
         + 0.03 * rng.standard_normal((M, d)))
    y = np.c_[t1, t2]
    cp = CircularProbe(isometry="torus").fit(X[:400], y[:400], seed=0)
    assert cp.score(X[400:], y[400:]) > 0.9
    sh = y[400:][rng.permutation(200)]
    assert abs(cp.score(X[400:], sh)) < 0.3


def test_ridge_mlp_confidence_probes_decode_linear_and_null():
    rng = np.random.default_rng(2)
    N, d = 400, 20
    W = rng.standard_normal(d)
    X = rng.standard_normal((N, d))
    y = X @ W + 0.1 * rng.standard_normal(N)
    Xtr, Xte, ytr, yte = X[:260], X[260:], y[:260], y[260:]
    for probe in (RidgeProbe(), MLPProbe(n_steps=250), ConfidenceProbe()):
        probe.fit(Xtr, ytr, seed=0)
        assert probe.score(Xte, yte) > 0.9
        # shuffled training labels -> no held-out R2
        probe.fit(Xtr, ytr[rng.permutation(len(ytr))], seed=0)
        assert probe.score(Xte, yte) < 0.2
    assert ConfidenceProbe().isometry == "monotone"


# --------------------------------------------------------------------------- #
# localization_atlas: peak at the planted truth_layer, GO wired in
# --------------------------------------------------------------------------- #
def test_localization_atlas_peaks_at_truth_layer():
    with tempfile.TemporaryDirectory() as root:
        ad = SyntheticAdapter(n_layers=6, d_single=16, truth_layer=4, score_layer=1,
                              seed=0, noise=0.4, name="synth_atlas")
        r = _build_cache(root, ad, n_tokens=450)
        tgt = TargetSpec("helix_phase", "real", "residue", "circle")
        atlas = localization_atlas(r, tgt, layers=r.layers(), nulls=12, seed=0)

        assert set(atlas) == set(r.layers())
        assert all(isinstance(v, ProbeResult) for v in atlas.values())
        any_res = next(iter(atlas.values()))
        # the decodability peak lands on the planted truth_layer
        assert any_res.best_layer == ad.truth_layer
        # not greyed, and the peak fractional depth is near truth_layer / (L-1)
        assert not any_res.greyed
        L = ad.n_layers
        assert abs(any_res.depth - ad.truth_layer / (L - 1)) < 0.15
        # the peak layer is a GO (beats nuisance AND random-init by the margin); shallow
        # non-decodable layers are not
        assert atlas[ad.truth_layer].go is True
        assert atlas[ad.truth_layer].score > atlas[ad.truth_layer].nuisance_score + GO_MARGIN
        assert atlas[0].go is False
        # the GO flag is exactly the pre-registered rule applied to the stored baselines (wiring)
        for res in atlas.values():
            assert res.go == decide_go(res.score, res.nuisance_score, res.random_init_score,
                                       res.margin, greyed=res.greyed)


def test_localization_atlas_greys_out_flat_target():
    with tempfile.TemporaryDirectory() as root:
        ad = SyntheticAdapter(n_layers=6, d_single=16, truth_layer=4, score_layer=1,
                              seed=1, noise=0.4, name="synth_flat")
        r = _build_cache(root, ad, n_tokens=450, seed=1)
        # flat_noise is independent of the activations at every layer -> non-decodable curve
        flat = TargetSpec("flat_noise", "real", "residue", "none")
        atlas = localization_atlas(r, flat, layers=r.layers(), nulls=12, seed=0)
        # whole atlas greyed, NO headline depth reported, and never a GO
        assert all(res.greyed for res in atlas.values())
        assert all(res.depth is None for res in atlas.values())
        assert all(res.go is False for res in atlas.values())
        assert all("GREYED" in res.note for res in atlas.values())


def test_atlas_confidence_target_peaks_at_score_layer():
    # the planted MODEL SCORE peaks at a DIFFERENT layer than the truth -> the atlas localizes it
    # there (the Δℓ double-dissociation that drives the headline).
    with tempfile.TemporaryDirectory() as root:
        ad = SyntheticAdapter(n_layers=7, d_single=16, truth_layer=5, score_layer=1,
                              seed=2, noise=0.4, name="synth_sc")
        r = _build_cache(root, ad, n_tokens=500, seed=2)
        sc = TargetSpec("plddt", "model_score", "residue", "monotone", producing_model="synth_sc")
        atlas = localization_atlas(r, sc, layers=r.layers(), nulls=10, seed=0)
        res = next(iter(atlas.values()))
        assert res.best_layer == ad.score_layer
        assert not res.greyed
        # the nuisance baseline must NOT trivially predict the score from its own column
        # (the target column is excluded); depth sits shallow (score_layer=1)
        assert res.depth < 0.5


def test_decide_go_margin_rule():
    # a probe that beats the nuisance baseline by < 0.15 is NOT a GO
    assert decide_go(0.80, nuisance_score=0.70, random_init_score=0.0) is False
    # beating BOTH baselines by >= the margin is a GO
    assert decide_go(0.95, nuisance_score=0.70, random_init_score=0.05) is True
    # a greyed (degenerate) curve is never a GO, however high the raw score
    assert decide_go(0.99, 0.0, 0.0, greyed=True) is False
    # close to the random-init control (< 0.15) is also not a GO
    assert decide_go(0.30, nuisance_score=0.0, random_init_score=0.20) is False


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
