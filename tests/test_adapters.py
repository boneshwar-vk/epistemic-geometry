#!/usr/bin/env python3
"""Unit tests for epistemic_geometry.models adapters.

Weight-free: exercises the ModelAdapter interface through SyntheticAdapter (which backs all CI),
and asserts the real adapters import and behave correctly *without* torch/esm/boltz installed.
Pure numpy + the project's metrics. Deterministic (everything seeded).

Run: python3 -m pytest tests/test_adapters.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from epistemic_geometry import metrics  # noqa: E402
from epistemic_geometry.models import (  # noqa: E402
    AF3Adapter,
    AdapterDependencyError,
    Boltz2Adapter,
    ESM3Adapter,
    ModelAdapter,
    ProtenixAdapter,
    RepSpec,
    RunOutput,
    SyntheticAdapter,
    TokenMap,
)

# Two synthetic models with DIFFERENT n_layers and different (truth, score) peak layers.
MODELS = [
    dict(n_layers=6, d_single=48, truth_layer=4, score_layer=1, seed=0),
    dict(n_layers=9, d_single=64, truth_layer=2, score_layer=7, seed=1),
]
N_TOKENS = 6000


# --------------------------------------------------------------------------- #
# decoding helpers (train-only fit, test-scored) — used to measure per-layer decodability
# --------------------------------------------------------------------------- #
def _split(n, seed=0):
    rng = np.random.default_rng(seed)
    tr = rng.random(n) < 0.6
    return tr, ~tr


def _lin_predict(X, y, tr, te):
    """OLS fit on train (with intercept), predict on test."""
    Xtr = np.c_[np.ones(int(tr.sum())), X[tr]]
    beta, *_ = np.linalg.lstsq(Xtr, y[tr], rcond=None)
    Xte = np.c_[np.ones(int(te.sum())), X[te]]
    return Xte @ beta


def _r2(X, y, tr, te):
    yhat = _lin_predict(X, y, tr, te)
    yte = y[te]
    ss_res = float(np.sum((yte - yhat) ** 2))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def _truth_corr(X, theta, tr, te):
    """Circular decodability up to isometry: linearly decode cos/sin, recover angle, align on truth."""
    cos_hat = _lin_predict(X, np.cos(theta), tr, te)
    sin_hat = _lin_predict(X, np.sin(theta), tr, te)
    theta_hat = np.arctan2(sin_hat, cos_hat)
    return metrics.circular_corr_up_to_isometry(theta[te], theta_hat)


def _argmax(d):
    return max(d, key=d.get)


# --------------------------------------------------------------------------- #
# SyntheticAdapter: planted truth and score peak at the intended (distinct) layers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cfg", MODELS)
def test_truth_and_score_peak_at_planted_layers(cfg):
    ad = SyntheticAdapter(**cfg)
    assert isinstance(ad, ModelAdapter)
    assert ad.is_activation_probed is True
    assert ad.n_layers == cfg["n_layers"]

    out = ad.run(N_TOKENS)
    acts = ad.hook_single(out, ad.layers())
    assert set(acts) == set(ad.layers())
    assert acts[0].shape == (N_TOKENS, cfg["d_single"])
    assert acts[0].dtype == np.float64  # fp16 storage -> fp32 math

    theta = out.truth["theta"]
    score = ad.extract_scores(out)["synth_score"]
    assert theta.shape == (N_TOKENS,) and score.shape == (N_TOKENS,)

    tr, te = _split(N_TOKENS, seed=7)
    truth_by_layer = {l: _truth_corr(acts[l], theta, tr, te) for l in ad.layers()}
    score_by_layer = {l: _r2(acts[l], score, tr, te) for l in ad.layers()}

    truth_peak = _argmax(truth_by_layer)
    score_peak = _argmax(score_by_layer)

    # truth is decodable, peaks exactly at truth_layer, and is a genuine circular identity there
    assert truth_peak == cfg["truth_layer"], (truth_by_layer, cfg)
    assert truth_by_layer[cfg["truth_layer"]] > 0.9
    # score peaks exactly at score_layer, which differs from the truth peak
    assert score_peak == cfg["score_layer"], (score_by_layer, cfg)
    assert score_peak != truth_peak
    assert score_by_layer[cfg["score_layer"]] > 0.5


def test_two_models_have_different_depths_and_independent_geometry():
    a = SyntheticAdapter(**MODELS[0])
    b = SyntheticAdapter(**MODELS[1])
    assert a.n_layers != b.n_layers
    # fractional-depth of each model's truth peak (cross-model comparisons use frac depth)
    assert 0.0 <= a.frac_depth(a.truth_layer) <= 1.0
    assert a.frac_depth(a.truth_layer) != b.frac_depth(b.truth_layer)
    # independent seeds -> different planted geometry
    assert not np.allclose(a._A_truth, b._A_truth[: a.d_single] if b.d_single >= a.d_single else b._A_truth)


def test_synthetic_is_deterministic():
    ad = SyntheticAdapter(n_layers=6, d_single=32, truth_layer=4, score_layer=1, seed=3)
    o1 = ad.run(500)
    o2 = ad.run(500)
    for l in ad.layers():
        assert np.array_equal(o1.single[l], o2.single[l])
    assert np.array_equal(o1.truth["theta"], o2.truth["theta"])
    assert np.array_equal(o1.scores["synth_score"], o2.scores["synth_score"])
    # a different master seed gives different activations
    other = SyntheticAdapter(n_layers=6, d_single=32, truth_layer=4, score_layer=1, seed=4)
    assert not np.array_equal(ad.run(500).single[0], other.run(500).single[0])


def test_synthetic_token_map_trivial():
    ad = SyntheticAdapter(n_layers=4, d_single=16, truth_layer=3, score_layer=0)
    out = ad.run(10)
    tm = ad.token_map(out)
    assert isinstance(tm, TokenMap) and len(tm) == 10
    assert tm.chain_id == ["A"] * 10
    assert tm.auth_resi == list(range(1, 11))
    assert tm.is_ligand == [False] * 10 and tm.is_modified == [False] * 10
    assert len(tm.as_rows()) == 10


def test_synthetic_accepts_sequences_and_builds_chains():
    ad = SyntheticAdapter(n_layers=4, d_single=16, truth_layer=3, score_layer=0)
    out = ad.run(["AAAA", "GGG"])
    tm = ad.token_map(out)
    assert len(tm) == 7
    assert tm.chain_id == ["A", "A", "A", "A", "B", "B", "B"]
    assert tm.auth_resi == [1, 2, 3, 4, 1, 2, 3]


def test_synthetic_pair_optional():
    with_pair = SyntheticAdapter(n_layers=5, d_single=32, truth_layer=3, score_layer=1, d_pair=16)
    out = with_pair.run(200)
    pair = with_pair.hook_pair(out, with_pair.layers())
    assert pair is not None
    assert pair[0].shape == (199, 16)
    assert pair[0].dtype == np.float64
    assert out.pair_index.shape == (199, 2)

    no_pair = SyntheticAdapter(n_layers=5, d_single=32, truth_layer=3, score_layer=1)
    assert no_pair.hook_pair(no_pair.run(50), no_pair.layers()) is None


def test_synthetic_rejects_bad_config():
    with pytest.raises(ValueError):
        SyntheticAdapter(n_layers=6, d_single=4, truth_layer=2, score_layer=1)  # d_single too small
    with pytest.raises(ValueError):
        SyntheticAdapter(n_layers=6, d_single=48, truth_layer=9, score_layer=1)  # layer out of range


def test_synthetic_allows_equal_layers_for_equal_depth_null():
    # Equal truth/score layers are ALLOWED (orthonormal directions -> no interference). This is the
    # EQUAL-DEPTH null the depth-sign calibration needs (delta_ell ~ 0, not significant).
    ad = SyntheticAdapter(n_layers=6, d_single=16, truth_layer=3, score_layer=3)
    out = ad.run(64)
    assert out.single[0].shape == (64, 16)


def test_rep_spec():
    ad = SyntheticAdapter(n_layers=6, d_single=48, truth_layer=4, score_layer=1)
    rs = ad.rep_spec("single")
    assert isinstance(rs, RepSpec)
    assert rs.rep_kind == "single" and rs.layers == list(range(6))
    assert rs.forward_protocol == "full_visible"


# --------------------------------------------------------------------------- #
# Real adapters: import with numpy alone; run() without torch raises an actionable error
# --------------------------------------------------------------------------- #
def _torch_present():
    import importlib.util

    return importlib.util.find_spec("torch") is not None


@pytest.mark.parametrize(
    "cls,name,d_pair",
    [(ESM3Adapter, "esm3", None), (Boltz2Adapter, "boltz2", 128)],
)
def test_activation_probed_real_adapters_import_and_require_deps(cls, name, d_pair):
    ad = cls()
    assert isinstance(ad, ModelAdapter)
    assert ad.is_activation_probed is True
    assert ad.name == name
    assert ad.n_layers > 0 and ad.d_single > 0
    assert ad.d_pair == d_pair
    if _torch_present():
        pytest.skip("torch is installed; the missing-dependency path is not exercised here")
    with pytest.raises(AdapterDependencyError) as exc:
        ad.run("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ")
    msg = str(exc.value).lower()
    assert "pip install" in msg  # the error is actionable


@pytest.mark.parametrize("cls,name", [(AF3Adapter, "af3"), (ProtenixAdapter, "protenix")])
def test_score_only_adapters_reject_hooks(cls, name):
    ad = cls()
    assert isinstance(ad, ModelAdapter)
    assert ad.is_activation_probed is False
    assert ad.name == name
    dummy = RunOutput(model=name, n_tokens=3, forward_protocol="diffusion", tokens=TokenMap.trivial(3))
    with pytest.raises(NotImplementedError):
        ad.hook_single(dummy, [0])
    with pytest.raises(NotImplementedError):
        ad.hook_pair(dummy, [0])


@pytest.mark.parametrize("cls", [AF3Adapter, ProtenixAdapter])
def test_score_only_run_requires_outputs(cls):
    ad = cls()
    with pytest.raises(FileNotFoundError):
        ad.run({"output_dir": "/nonexistent/path/does/not/exist", "name": "x"})
    with pytest.raises(ValueError):
        ad.run("not-a-valid-inputs-spec")


def test_score_only_parses_minimal_cif(tmp_path):
    # a tiny 3-residue mmCIF: two protein residues (chain A) + one ligand (HETATM)
    cif = tmp_path / "model.cif"
    cif.write_text(
        "data_test\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "ATOM   N  MET A 1 ?\n"
        "ATOM   CA MET A 1 ?\n"
        "ATOM   C  MET A 1 ?\n"
        "ATOM   CA GLY A 2 ?\n"
        "HETATM C1 LIG B 1 ?\n"
        "HETATM O  HOH A 3 ?\n"
    )
    summary = tmp_path / "s.json"
    summary.write_text('{"ptm": 0.8, "iptm": 0.5}')
    ad = AF3Adapter()
    out = ad.run({"confidence_json": str(summary), "model_cif": str(cif)})
    tm = ad.token_map(out)
    assert len(tm) == 3  # MET(CA), GLY(CA), LIG(HETATM); water dropped
    assert tm.chain_id == ["A", "A", "B"]
    assert tm.auth_resi == [1, 2, 1]
    assert tm.is_ligand == [False, False, True]
    sc = ad.extract_scores(out)
    assert sc["ptm"] == 0.8 and sc["iptm"] == 0.5


# --------------------------------------------------------------------------- #
# Recycle/seed pinning + the diffusion-determinism carve-out (M-S9, plumbing #2/#7)
# --------------------------------------------------------------------------- #
def test_boltz2_pins_recycle_seed_and_caches_trunk_not_diffusion():
    ad = Boltz2Adapter()
    # recycle + seed are pinned and exposed (cache at the final recycle)
    assert isinstance(ad.n_recycle, int) and ad.n_recycle >= 1
    assert isinstance(ad.seed, int)
    # the probed reps are the RECYCLING TRUNK (deterministic given inputs+recycles), NOT diffusion:
    # the carve-out forbids claiming determinism where diffusion noise enters.
    assert ad.forward_protocol == "iterative"
    # the pins are instance-settable (so conditions can share identical recycle/seed/noise)
    other = Boltz2Adapter(n_recycle=5, seed=7)
    assert other.n_recycle == 5 and other.seed == 7


def test_activation_probed_adapters_never_read_a_diffusion_forward():
    """Diffusion reps are seed/noise-dependent; the carve-out says we never cache activations from a
    diffusion forward. So every activation-probed adapter must use full_visible or iterative."""
    probed = [
        SyntheticAdapter(n_layers=4, d_single=16, truth_layer=3, score_layer=0),
        ESM3Adapter(),
        Boltz2Adapter(),
    ]
    for ad in probed:
        assert ad.is_activation_probed is True
        assert ad.forward_protocol in ("full_visible", "iterative"), (ad.name, ad.forward_protocol)
        assert ad.forward_protocol != "diffusion"


def test_score_only_adapters_are_diffusion_and_unprobed():
    """AF3/Protenix are diffusion decoders consumed SCORE-ONLY: no activation caching, so no
    determinism is claimed on the diffusion reps (carve-out respected)."""
    for cls in (AF3Adapter, ProtenixAdapter):
        ad = cls()
        assert ad.is_activation_probed is False
        assert ad.forward_protocol == "diffusion"


# --------------------------------------------------------------------------- #
# M6: the ESM3 adapter passes BOTH confidence signals through as `c`
# --------------------------------------------------------------------------- #
def test_esm3_extract_scores_carries_both_confidence_signals():
    ad = ESM3Adapter()
    # run() needs torch+weights; the plumbing from a RunOutput is weight-free and is what the cache
    # stamps with provenance. Both pLDDT and structure-token predictive entropy must survive.
    out = RunOutput(
        model="esm3", n_tokens=3, forward_protocol="full_visible", tokens=TokenMap.trivial(3),
        single=None,
        scores={"plddt": np.array([0.9, 0.5, 0.3]), "struct_entropy": np.array([0.1, 1.2, 2.0])},
    )
    sc = ad.extract_scores(out)
    assert set(sc) == {"plddt", "struct_entropy"}
    assert np.allclose(sc["struct_entropy"], [0.1, 1.2, 2.0])


# --------------------------------------------------------------------------- #
# Score-only mmCIF parse: ligand ATOM EXPLOSION collapses to one residue token; isolated constant
# --------------------------------------------------------------------------- #
def test_scoreonly_multiatom_ligand_collapses_and_modified_is_isolated_constant():
    from epistemic_geometry.models import _scoreonly

    # the modified-residue default is an ISOLATED top-level constant, not buried in logic (item 6)
    assert hasattr(_scoreonly, "_DETECT_MODIFIED_DEFAULT")
    assert _scoreonly._DETECT_MODIFIED_DEFAULT is False


def test_scoreonly_cif_ligand_atoms_collapse_to_one_token(tmp_path):
    # a ligand (chain B, resi 1) with THREE HETATM atoms must become ONE ligand residue token
    cif = tmp_path / "model.cif"
    cif.write_text(
        "data_test\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "ATOM   CA  MET A 1 ?\n"
        "ATOM   CA  GLY A 2 ?\n"
        "HETATM C1  LIG B 1 ?\n"
        "HETATM C2  LIG B 1 ?\n"   # same ligand residue, 2nd atom
        "HETATM O3  LIG B 1 ?\n"   # same ligand residue, 3rd atom
    )
    summary = tmp_path / "s.json"
    summary.write_text('{"ptm": 0.7}')
    out = AF3Adapter().run({"confidence_json": str(summary), "model_cif": str(cif)})
    tm = AF3Adapter().token_map(out)
    assert len(tm) == 3  # MET, GLY, and ONE collapsed ligand token (not 3 atoms)
    assert tm.is_ligand == [False, False, True]
    assert tm.is_modified == [False, False, False]  # isolated-constant default
    assert tm.chain_id == ["A", "A", "B"]


if __name__ == "__main__":
    sys.exit(pytest.main([os.path.abspath(__file__), "-q"]))
