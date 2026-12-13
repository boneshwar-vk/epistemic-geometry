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

from epistemic_geometry.sweep import _aggregate_and_bh, _one_sided_p, _two_sided_p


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
