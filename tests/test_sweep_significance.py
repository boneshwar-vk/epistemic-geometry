"""Regression tests for the Delta-ell / BH significance machinery.

These lock silent-killer fixes found in adversarial statistical + code review:

  #1  a collapsed or non-finite bootstrap SE must NOT yield p=0 -> auto-significant.
      It must be NaN (unresolved), and a NaN p can never be counted significant.
  #2  (locked by construction) a failed Delta-ell bootstrap is flagged underpowered and,
      because significance now also requires the CI to exclude zero, can never print as
      significant with a NaN interval.
  #3  BH / heatmap pooling must key on target PROVENANCE (target_key), not the bare score
      name, so the SAME score emitted by two producers (plddt@esm3 vs plddt@boltz2) is not
      blended into one BH cell with one shared, mis-sized p/q.
"""
import math

import numpy as np
import pandas as pd
import pytest

from epistemic_geometry.sweep import _aggregate_and_bh, _one_sided_p, _two_sided_p, run_sweep


@pytest.mark.parametrize("bad_se", [0.0, -1.0, float("nan"), float("inf")])
def test_degenerate_se_yields_nan_not_zero(bad_se):
    # The exact landmine: se<=0 / non-finite previously returned 0.0 -> q=0 -> significant.
    assert math.isnan(_two_sided_p(-0.6, bad_se))
    assert math.isnan(_one_sided_p(-0.6, bad_se))


def test_nonfinite_estimate_is_unresolved():
    assert math.isnan(_two_sided_p(float("nan"), 0.1))
    assert math.isnan(_one_sided_p(float("inf"), 0.1))


def test_finite_se_still_resolves_to_a_normal_p():
    assert _two_sided_p(0.0, 0.1) == pytest.approx(1.0)        # zero effect -> p=1
    p = _two_sided_p(0.5, 0.1)
    assert 0.0 < p <= 1.0                                       # real effect -> p in (0,1]
    assert _two_sided_p(5.0, 0.1) < _two_sided_p(0.5, 0.1)      # bigger z -> smaller p


def test_bh_pooling_keys_on_provenance_not_bare_name():
    # Two targets share the bare name "plddt" but differ in provenance (target_key). They must
    # receive DISTINCT p_decode -- pooling by name would blend two different objects into one cell.
    # esm3: score >> random-init  (large POSITIVE gap -> one-sided p ~ 0)
    # boltz2: score <  random-init (NEGATIVE gap        -> one-sided p ~ 1)
    # If the two were pooled by the bare name "plddt", the mixed gap would give one blended p for
    # both rows; keyed on provenance they get opposite p's.
    rows = []
    for tkey, score in (("plddt@esm3", 0.90), ("plddt@boltz2", 0.02)):
        for seed in range(4):
            rows.append(dict(model="esm3", target="plddt", target_key=tkey,
                             category="all", split="s", layer=0,
                             score=score + 0.002 * seed, random_init_score=0.10))
    out = _aggregate_and_bh(pd.DataFrame(rows), boot_seed=0, B=200)
    p_esm3 = out.loc[out.target_key == "plddt@esm3", "p_decode"].unique()
    p_boltz = out.loc[out.target_key == "plddt@boltz2", "p_decode"].unique()
    assert len(p_esm3) == 1 and len(p_boltz) == 1
    assert p_esm3[0] < 0.05 < 0.5 < p_boltz[0]  # opposite verdicts -> provenance-separated, not pooled


def _tiny_cache_with_k_clusters(root, k_clusters, name="synth_mc", n_tokens=96):
    """Build a minimal real cache (SyntheticAdapter -> rows_from_run -> CacheWriter) whose TEST
    residues fall into a known small number of clusters, with a frozen matching split."""
    from epistemic_geometry.data.cache import CacheReader, CacheWriter, rows_from_run
    from epistemic_geometry.data.splits import SplitSpec, freeze_split
    from epistemic_geometry.models.synthetic import SyntheticAdapter

    items = [{"id": f"cl{c}", "cluster_id": f"cl{c}"} for c in range(k_clusters)]
    manifest = freeze_split(
        SplitSpec(name="mc", method="mmseqs_time",
                  params={"train_frac": 0.5, "val_frac": 0.0, "test_frac": 0.5}),
        items)
    ad = SyntheticAdapter(n_layers=4, d_single=8, truth_layer=1, score_layer=2, seed=3, name=name)
    out = ad.run({"n_tokens": n_tokens})
    a, b = out.truth["theta1"], out.truth["theta2"]
    c = np.asarray(out.scores["synth_score"])
    out.scores = {"plddt": c}
    single, pair, meta = rows_from_run(out, ground_truth={"helix_phase": a, "phi": a, "psi": b})
    for i, r in enumerate(meta):
        cl = f"cl{i % k_clusters}"
        r["cluster_id"] = cl
        r["split_tag"] = manifest.assignments[cl]
        r["score__scorer__conf"] = float(c[i])
    w = CacheWriter(root, name, d_single=ad.d_single, d_pair=None, layers=ad.layers())
    w.add_chain("A", None, single, pair, meta)
    w.finalize(manifest.content_sha256, "mc")
    rd = CacheReader(root, name)
    rd.verify_integrity()
    return rd


def test_min_clusters_gate_flags_low_cluster_cells(tmp_path):
    # M3: the power gate must count non-redundant CLUSTERS, not residues. A cell with only a few
    # TEST clusters must be flagged underpowered when min_clusters exceeds that count, regardless of
    # how many residues it holds.
    from epistemic_geometry.data.targets import TargetSpec

    rd = _tiny_cache_with_k_clusters(str(tmp_path), k_clusters=4)
    targets = [TargetSpec("helix_phase", "real", "residue", "circle"),
               TargetSpec("conf", "model_score", "residue", "monotone", producing_model="scorer")]
    common = dict(categories=[None], split="mc", seeds=[0, 1], nulls=3, bootstrap=40)

    off = run_sweep({"synth_mc": rd}, targets, min_clusters=0, **common).delta_ell
    hi = run_sweep({"synth_mc": rd}, targets, min_clusters=50, **common).delta_ell
    row_off = off[(off["truth"] == "helix_phase") & (off["score"] == "conf")].iloc[0]
    row_hi = hi[(hi["truth"] == "helix_phase") & (hi["score"] == "conf")].iloc[0]

    assert int(row_off["n_clusters"]) <= 4            # only the planted clusters are independent
    assert not bool(row_off["underpowered"])          # 4 clusters ok when the gate is off
    assert bool(row_hi["underpowered"])               # same cell flagged when min_clusters=50
    assert not bool(row_hi["significant"])            # and therefore never significant
