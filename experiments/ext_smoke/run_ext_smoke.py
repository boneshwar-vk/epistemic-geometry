#!/usr/bin/env python3
"""ext_smoke -- the WEIGHT-FREE end-to-end integration gate (interfaces.md §10).

This is the standing CI gate: it exercises the ENTIRE Plan-1 pipeline on planted data, through the
REAL code paths (CacheWriter + rows_from_run -> frozen split -> localization atlas -> dictionaries
-> truth-vs-confidence Delta-ell -> forest/heatmap reductions), with no model weights and on CPU.

It builds TWO ``SyntheticAdapter`` caches with DIFFERENT layer counts, each planting a TRUTH torus
shallow (``truth_layer``) and a model-confidence signal deeper (``score_layer``), writes them via
``CacheWriter`` + the ``rows_from_run`` join helper, freezes a hashed split, then asserts:

  (1) CIRCULARITY GUARD -- a model's OWN score decoded from its OWN activations is labelled
      ``self_score_trivial`` and never enters a reported Delta-ell;
  (2) ``align`` reports coverage (never silently drops) across the two different-size caches;
  (3) Delta-ell is recovered IN FRACTIONAL DEPTH with the PLANTED SIGN -- truth shallower than the
      confidence signal => Delta-ell < 0 -- consistently across BOTH models (cross-model sign);
  (4) size / MSA-depth enter as a regressed COVARIATE, with a size-facet NEGATIVE CONTROL (a target
      that is purely the size covariate is predicted by the nuisance baseline but is NOT found in
      the activations -> greyed / not-GO);
  (5) underpowered strata are FLAGGED;
  (6) the forest-plot reduction RENDERS (matplotlib, or the text fallback);
  (7) the committed Phase-0 / MPU-0 numbers REPRODUCE.

Runnable two ways: ``python experiments/ext_smoke/run_ext_smoke.py`` (prints a report, exits
nonzero on failure) and ``pytest tests/test_ext_smoke.py`` (each assertion a test).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_REPO, "src"))

from epistemic_geometry.controls import NuisanceBaseline  # noqa: E402
from epistemic_geometry.data.cache import CacheReader, CacheWriter, rows_from_run  # noqa: E402
from epistemic_geometry.data.splits import SplitSpec, freeze_split  # noqa: E402
from epistemic_geometry.data.targets import TargetSpec  # noqa: E402
from epistemic_geometry.dictionaries import (CircularBlock, EuclideanBlock,  # noqa: E402
                                             TopKSAE, matched_bits)
from epistemic_geometry.models.synthetic import SyntheticAdapter  # noqa: E402
from epistemic_geometry.sweep import run_sweep  # noqa: E402
from epistemic_geometry import viz  # noqa: E402

# Two models with DIFFERENT layer counts; truth SHALLOW, confidence DEEP, in BOTH.
_MODELS = [
    {"name": "synth_small", "n_layers": 6, "truth_layer": 1, "score_layer": 4, "seed": 0,
     "n_tokens": 300},
    # different n_layers AND a different residue count -> align reports partial coverage
    {"name": "synth_big", "n_layers": 9, "truth_layer": 2, "score_layer": 6, "seed": 1,
     "n_tokens": 340},
]
_D_SINGLE = 16
_N_TOKENS = 320
_N_CLUSTERS = 12
_SEEDS = (0, 1, 2, 3, 4)
_NULLS = 5
_BOOT = 150
_UNDERPOWERED_MIN = 30


# --------------------------------------------------------------------------- #
# build the planted caches through the REAL CacheWriter + rows_from_run
# --------------------------------------------------------------------------- #
def _freeze_shared_split(seed: int = 0):
    """Freeze a hashed cluster split shared by both caches (split-before-anything)."""
    rng = np.random.default_rng(seed)
    items = [{"id": f"cl{c}", "cluster_id": f"cl{c}"} for c in range(_N_CLUSTERS)]
    spec = SplitSpec(name="synthsplit", method="mmseqs_time",
                     params={"train_frac": 0.6, "val_frac": 0.0, "test_frac": 0.4})
    manifest = freeze_split(spec, items)
    return manifest


def _build_cache(root, mcfg, manifest):
    """Build one model's cache via rows_from_run; plant an EXTERNAL scorer column (non-circular
    Delta-ell score) and the model's OWN plddt column (the circular self-score), plus an MSA-depth
    nuisance covariate, a size facet, and a size-only negative-control target.
    """
    ad = SyntheticAdapter(n_layers=mcfg["n_layers"], d_single=_D_SINGLE,
                          truth_layer=mcfg["truth_layer"], score_layer=mcfg["score_layer"],
                          seed=mcfg["seed"], noise=0.4, name=mcfg["name"])
    out = ad.run({"n_tokens": mcfg.get("n_tokens", _N_TOKENS)})
    a = out.truth["theta1"]
    b = out.truth["theta2"]
    c = np.asarray(out.scores["synth_score"])  # the planted confidence signal (peaks at score_layer)

    # stamp the model's OWN confidence as plddt (self-score -> self_score_trivial on this model)
    out.scores = {"plddt": c}
    gt = {"helix_phase": a, "phi": a, "psi": b}
    single, pair, meta = rows_from_run(out, ground_truth=gt)

    rng = np.random.default_rng(mcfg["seed"] + 101)
    # per-cluster MSA depth (N_eff): a NUISANCE covariate (never the physical truth)
    cluster_neff = {f"cl{cl}": float(rng.uniform(5.0, 500.0)) for cl in range(_N_CLUSTERS)}
    neff_vals = sorted(cluster_neff.values())
    neff_median = neff_vals[len(neff_vals) // 2]

    n = len(meta)
    for i, r in enumerate(meta):
        cl = f"cl{i % _N_CLUSTERS}"
        r["cluster_id"] = cl
        r["split_tag"] = manifest.assignments[cl]
        neff = cluster_neff[cl]
        r["n_eff"] = neff  # regressed as a nuisance covariate by NuisanceBaseline
        # a size-facet from MSA depth (annotation-derived, not a model output)
        r["category_size"] = "large" if neff >= neff_median else "small"
        # a deliberately RARE facet (few residues) to force an underpowered flag
        if i % 23 == 0:
            r["category_size"] = "rare"
        # the EXTERNAL scorer's confidence (non-circular Delta-ell score target)
        r["score__scorer__conf"] = float(c[i])
        # size-only NEGATIVE CONTROL target: a deterministic function of the size covariate
        # (predictable from nuisance, NOT present in the activations)
        r["size_control"] = float(neff / 500.0 + 0.01 * (i % 7))

    w = CacheWriter(root, ad.name, d_single=ad.d_single, d_pair=None, layers=ad.layers())
    w.add_chain("A", None, single, pair, meta)
    w.finalize(manifest.content_sha256, "extsmoke")
    rd = CacheReader(root, ad.name)
    rd.verify_integrity()
    return ad, rd


def _build_null_cache(root, manifest, name="synth_null_equaldepth",
                      n_layers=6, depth=3, seed=7, n_tokens=320):
    """EQUAL-DEPTH null (review A#7/A#8): plant the truth AND the confidence signal to commit at
    the SAME layer. With no depth separation the pipeline MUST NOT report a significant delta_ell
    -- this is the type-I (false-positive) calibration the depth-sign claim was missing. It is the
    control that distinguishes 'truth commits shallower than confidence' from an estimator that
    reads any pair of curves as separated.
    """
    ad = SyntheticAdapter(n_layers=n_layers, d_single=_D_SINGLE,
                          truth_layer=depth, score_layer=depth,  # SAME layer -> no depth gap
                          seed=seed, noise=0.4, name=name)
    out = ad.run({"n_tokens": n_tokens})
    a, b = out.truth["theta1"], out.truth["theta2"]
    c = np.asarray(out.scores["synth_score"])
    out.scores = {"plddt": c}
    single, pair, meta = rows_from_run(out, ground_truth={"helix_phase": a, "phi": a, "psi": b})
    for i, r in enumerate(meta):
        cl = f"cl{i % _N_CLUSTERS}"
        r["cluster_id"] = cl
        r["split_tag"] = manifest.assignments[cl]
        r["score__scorer__conf"] = float(c[i])
    w = CacheWriter(root, ad.name, d_single=ad.d_single, d_pair=None, layers=ad.layers())
    w.add_chain("A", None, single, pair, meta)
    w.finalize(manifest.content_sha256, "extsmoke")
    rd = CacheReader(root, ad.name)
    rd.verify_integrity()
    return ad, rd


# --------------------------------------------------------------------------- #
# the full run
# --------------------------------------------------------------------------- #
def run(root: str | None = None) -> dict:
    tmp = None
    if root is None:
        tmp = tempfile.TemporaryDirectory()
        root = tmp.name
    manifest = _freeze_shared_split()
    adapters, readers = {}, {}
    for mcfg in _MODELS:
        ad, rd = _build_cache(root, mcfg, manifest)
        adapters[ad.name] = ad
        readers[ad.name] = rd

    # (2) align the two DIFFERENT-size caches -> coverage report, never silent
    align = readers["synth_small"].align(readers["synth_big"])

    # targets: truth (circle), external scorer confidence (non-self), each model's OWN plddt
    # (self -> trivial), and the size-only negative control.
    targets = [
        TargetSpec("helix_phase", "real", "residue", "circle"),
        TargetSpec("conf", "model_score", "residue", "monotone", producing_model="scorer"),
        TargetSpec("size_control", "real", "residue", "none"),
    ]
    for name in readers:
        targets.append(TargetSpec("plddt", "model_score", "residue", "monotone",
                                  producing_model=name))

    categories = [None,
                  {"column": "category_size", "value": "small", "name": "size_small"},
                  {"column": "category_size", "value": "large", "name": "size_large"},
                  {"column": "category_size", "value": "rare", "name": "size_rare"}]

    res = run_sweep(readers, targets, categories=categories, split="synthsplit",
                    seeds=_SEEDS, nulls=_NULLS, bootstrap=_BOOT,
                    underpowered_min=_UNDERPOWERED_MIN)

    # (dict leg) matched-bits on a truth layer of the small model (circle geometry)
    rd = readers["synth_small"]
    tl = adapters["synth_small"].truth_layer
    Xtr, _ = rd.read_single(tl, split_tag="train")
    Xte, _ = rd.read_single(tl, split_tag="test")
    mb = matched_bits([TopKSAE(width=24, k=4, seed=0),
                       EuclideanBlock(n_groups=8, b=2, l0=2, seed=0),
                       CircularBlock(n_groups=1, seed=0)],
                      Xtr, Xte, TargetSpec("helix_phase", "real", "residue", "circle"))

    # (4) size as a regressed covariate: the nuisance baseline predicts size_control well.
    nb_scores = {}
    for m, rdr in readers.items():
        Xtr_, mtr = rdr.read_single(adapters[m].truth_layer, split_tag="train")
        Xte_, mte = rdr.read_single(adapters[m].truth_layer, split_tag="test")
        ok_tr = np.isfinite(mtr["size_control"].astype(float)).to_numpy()
        ok_te = np.isfinite(mte["size_control"].astype(float)).to_numpy()
        nb = NuisanceBaseline(isometry="none")
        nb.fit(mtr[ok_tr].reset_index(drop=True),
               mtr["size_control"].astype(float).to_numpy()[ok_tr], seed=0)
        nb_scores[m] = float(nb.score(mte[ok_te].reset_index(drop=True),
                                      mte["size_control"].astype(float).to_numpy()[ok_te]))

    # (6) forest + heatmap reductions render (mpl or text fallback)
    forest = viz.forest_plot(res.delta_ell)
    heatmap = viz.heatmap(res.atlas)

    # (7) phase-0 / mpu-0 reproduction
    repro = _reproduce_phase0_mpu0()

    # (8) depth-sign NULL (review A#7/A#8): truth and confidence planted at the SAME layer ->
    # no depth separation -> delta_ell must be ~0 and NOT significant (type-I calibration).
    ad_null, rd_null = _build_null_cache(root, manifest)
    res_null = run_sweep(
        {ad_null.name: rd_null},
        [TargetSpec("helix_phase", "real", "residue", "circle"),
         TargetSpec("conf", "model_score", "residue", "monotone", producing_model="scorer")],
        categories=[None], split="synthsplit", seeds=_SEEDS, nulls=_NULLS,
        bootstrap=_BOOT, underpowered_min=_UNDERPOWERED_MIN)

    out = {
        "root": root, "_tmp": tmp, "manifest": manifest, "readers": readers,
        "adapters": adapters, "align": align, "sweep": res, "matched_bits": mb,
        "nuisance_size_scores": nb_scores, "forest": forest, "heatmap": heatmap,
        "repro": repro, "sweep_null_equaldepth": res_null,
        "split_hash": manifest.content_sha256,
    }
    return out


# --------------------------------------------------------------------------- #
# phase-0 / mpu-0 reproduction (fresh import so the module-global RNG is reset)
# --------------------------------------------------------------------------- #
def _fresh_import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reproduce_phase0_mpu0() -> dict:
    # Phase-0: call run_circle/run_torus in main()'s order from a fresh RNG.
    p0 = _fresh_import(os.path.join(_REPO, "experiments", "phase0_synthetic",
                                    "phase0_synthetic.py"), "eg_phase0_repro")
    circle_clean = p0.run_circle(noise=0.05, radial_noise=0.0)
    _ = p0.run_circle(noise=0.05, radial_noise=0.15)
    _ = p0.run_torus(noise=0.05)
    with open(os.path.join(_REPO, "experiments", "phase0_synthetic",
                           "phase0_results.json")) as f:
        p0_committed = json.load(f)

    # MPU-0: call run(rho) in main()'s order from a fresh RNG.
    m0 = _fresh_import(os.path.join(_REPO, "experiments", "mpu0_truth_vs_confidence",
                                    "mpu0_truth_vs_confidence.py"), "eg_mpu0_repro")
    mpu_rows = [m0.run(rho) for rho in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)]
    with open(os.path.join(_REPO, "experiments", "mpu0_truth_vs_confidence",
                           "mpu0_results.json")) as f:
        m0_committed = json.load(f)

    return {"phase0_fresh": circle_clean, "phase0_committed": p0_committed["circle_clean"],
            "mpu0_fresh": mpu_rows, "mpu0_committed": m0_committed["sweep"]}


# --------------------------------------------------------------------------- #
# the assertions (shared by __main__ and pytest)
# --------------------------------------------------------------------------- #
def checks(res: dict) -> list:
    """Return a list of (name, ok, detail). Each is also a pytest assertion target."""
    out = []
    sweep = res["sweep"]
    atlas = sweep.atlas
    delta = sweep.delta_ell

    # (1) circularity guard: each model's OWN plddt is labelled self_score_trivial, and never a Δℓ
    self_cells = atlas[(atlas["target"] == "plddt") &
                       (atlas["legality"] == "self_score_trivial")]
    self_ok = len(self_cells) > 0
    # the self-score never appears as a Δℓ 'score' target
    no_self_in_delta = True
    if not delta.empty:
        for _, r in delta.iterrows():
            if r["score"] == "plddt":
                no_self_in_delta = False
    out.append(("circularity_guard_self_score_trivial", bool(self_ok and no_self_in_delta),
                f"self_score_trivial cells={len(self_cells)}, self-score-in-delta={not no_self_in_delta}"))

    # (2) align reports coverage (never silent)
    al = res["align"]
    cov_ok = (0.0 <= al.coverage <= 1.0) and isinstance(al.dropped, dict) and len(al.dropped) > 0
    out.append(("align_reports_coverage", bool(cov_ok),
                f"coverage={al.coverage:.3f}, dropped_keys={sorted(al.dropped)[:4]}"))

    # (3) Δℓ recovered in fractional depth with the planted sign, for BOTH models (all category)
    conf_all = delta[(delta["truth"] == "helix_phase") & (delta["score"] == "conf") &
                     (delta["category"] == "all")] if not delta.empty else delta
    signs = {}
    sign_ok = len(conf_all) >= 2
    for _, r in conf_all.iterrows():
        signs[r["model"]] = r["delta_ell"]
        if not (r["delta_ell"] < 0):
            sign_ok = False
    out.append(("delta_ell_planted_sign_negative_both_models", bool(sign_ok),
                f"delta_ell per model (all cat): "
                + ", ".join(f"{m}={v:+.3f}" for m, v in signs.items())))

    # (4) size/MSA regressed covariate + size-facet negative control
    nb = res["nuisance_size_scores"]
    covariate_ok = all(v > 0.3 for v in nb.values())  # nuisance predicts size_control
    sc_cells = atlas[atlas["target"] == "size_control"]
    # the negative control must NOT light up as a GO in the activations
    sc_no_go = bool((sc_cells["go"] != True).all()) and len(sc_cells) > 0
    out.append(("size_covariate_regressed_and_negative_control", bool(covariate_ok and sc_no_go),
                f"nuisance R2 size={ {m: round(v,3) for m,v in nb.items()} }, "
                f"size_control GO cells={int((sc_cells['go'] == True).sum())}"))

    # (5) underpowered strata flagged
    atlas_up = bool(atlas["underpowered"].any())
    delta_up = bool(delta["underpowered"].any()) if not delta.empty else False
    out.append(("underpowered_strata_flagged", bool(atlas_up or delta_up),
                f"atlas_underpowered={atlas_up}, delta_underpowered={delta_up}"))

    # (6) forest-plot reduction renders (text at minimum)
    forest = res["forest"]
    forest_ok = isinstance(forest.text, str) and "FOREST PLOT" in forest.text and \
        len(forest.data.get("labels", [])) > 0
    out.append(("forest_plot_renders", bool(forest_ok),
                f"has_mpl={forest.mpl is not None}, n_rows={len(forest.data.get('labels', []))}"))

    # (7) Phase-0 / MPU-0 numbers reproduce
    repro = res["repro"]
    p0f, p0c = repro["phase0_fresh"], repro["phase0_committed"]
    p0_ok = (abs(p0f["angle_recovery_corr_up_to_isometry"]
                 - p0c["angle_recovery_corr_up_to_isometry"]) < 1e-3
             and abs(p0f["curved_minus_flat"] - p0c["curved_minus_flat"]) < 5e-3
             and p0f["scalar_atoms_to_reach_eps"] == p0c["scalar_atoms_to_reach_eps"])
    mpu_ok = True
    for fr, co in zip(repro["mpu0_fresh"], repro["mpu0_committed"]):
        if abs(fr["angle_recovery_up_to_isometry"] - co["angle_recovery_up_to_isometry"]) > 1e-3:
            mpu_ok = False
        if abs(fr["trust_minus_confidence"] - co["trust_minus_confidence"]) > 1e-3:
            mpu_ok = False
    out.append(("phase0_mpu0_reproduce", bool(p0_ok and mpu_ok),
                f"phase0 recov={p0f['angle_recovery_corr_up_to_isometry']} "
                f"(tie={p0f['curved_minus_flat']}), mpu0_ok={mpu_ok}"))

    # (8) depth-sign NULL: equal-depth truth/score must NOT be called significant (type-I control).
    # With no depth separation the bootstrap CI must INCLUDE zero -- this is the calibration that
    # proves a significant Delta-ell<0 elsewhere is a real depth gap, not an estimator artifact.
    dn = res["sweep_null_equaldepth"].delta_ell
    nrow = dn[(dn["truth"] == "helix_phase") & (dn["score"] == "conf")] if not dn.empty else dn
    if len(nrow) == 0:
        null_ok, null_detail = False, "equal-depth null produced no helix_phase-vs-conf Delta-ell row"
    else:
        r0 = nrow.iloc[0]
        sig = bool(r0["significant"])
        ci_excl = bool(r0.get("ci_excludes_zero", True))
        null_ok = (not sig) and (not ci_excl)   # CI includes zero -> not significant
        null_detail = (f"equal-depth delta_ell={float(r0['delta_ell']):+.3f} "
                       f"CI=[{float(r0['ci_lo']):+.3f},{float(r0['ci_hi']):+.3f}] "
                       f"significant={sig} (must be False)")
    out.append(("depth_sign_null_equal_depth_not_significant", bool(null_ok), null_detail))

    return out


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main() -> bool:
    res = run()
    results = checks(res)
    print("=" * 84)
    print("EXT-SMOKE -- weight-free end-to-end integration gate (interfaces.md §10)")
    print("=" * 84)
    all_ok = True
    for name, ok, detail in results:
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} {detail}")
    print("-" * 84)
    print("Delta-ell table (truth vs confidence):")
    d = res["sweep"].delta_ell
    if not d.empty:
        cols = [c for c in ["truth", "score", "model", "category", "delta_ell", "ci_lo", "ci_hi",
                            "sign", "q_holm", "significant", "underpowered"] if c in d.columns]
        print(d[d["category"] == "all"][cols].to_string(index=False))
    print("-" * 84)
    print(res["forest"].text)
    print("-" * 84)
    print(f"split hash: {res['split_hash']}")
    print("GATE ext-smoke:", "GO -> weight-free pipeline is sound." if all_ok
          else "NO-GO -> a pipeline invariant broke (see FAIL above).")
    if res.get("_tmp") is not None:
        res["_tmp"].cleanup()
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
