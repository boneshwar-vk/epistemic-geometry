"""M6 regression: the residue join must assert amino-acid SEQUENCE IDENTITY, not just keys.

``align()`` matches on ``(chain, resi, insertion_code)`` via Jaccard coverage. A CONSTANT
residue-offset mis-join (His-tag, auth != label numbering) reads as HIGH key-coverage while being
silently wrong. These tests pin that:

  * a constant-offset join (same residue numbers, DIFFERENT sequence) is REFUSED;
  * an identical-sequence join PASSES with correct coverage and a clean sequence audit;
  * an unknown ("") sequence on either side is not asserted against (synthetic / sequence-free
    caches are unaffected);
  * the amino-acid identity flows from a ``TokenMap`` through ``rows_from_run`` into meta (the path
    the ESM3 adapter now uses to carry its input sequence onto an otherwise-trivial token map).
"""
import tempfile

import numpy as np
import pytest

from epistemic_geometry.data.cache import CacheReader, CacheWriter, rows_from_run
from epistemic_geometry.models.base import RunOutput, TokenMap


def _write(root, name, resis, seq):
    """Write a one-chain cache whose residues carry explicit auth numbering + an AA sequence."""
    w = CacheWriter(root, name, d_single=2, d_pair=None, layers=[0])
    meta = [{"auth_resi": r, "token_index": i, "insertion_code": "", "aa": a}
            for i, (r, a) in enumerate(zip(resis, seq))]
    w.add_chain("A", None, {0: np.zeros((len(resis), 2), np.float32)}, None, meta)
    w.finalize("s", "c")
    return CacheReader(root, name)


def test_constant_offset_join_is_refused():
    # Both caches number residues 1..5, so a key-only Jaccard match reports coverage 1.0 -- but the
    # sequences are offset by one (the His-tag / auth!=label case). Must refuse.
    with tempfile.TemporaryDirectory() as root:
        ra = _write(root, "mA", [1, 2, 3, 4, 5], "MKTVL")
        rb = _write(root, "mB", [1, 2, 3, 4, 5], "KTVLA")  # same numbers, shifted sequence
        with pytest.raises(ValueError) as e:
            ra.align(rb)
        msg = str(e.value)
        assert "SEQUENCE-IDENTITY" in msg
        # the audit noticed every matched residue disagrees despite high key coverage
        assert "5 of 5" in msg


def test_identical_sequence_join_passes_with_correct_coverage():
    with tempfile.TemporaryDirectory() as root:
        ra = _write(root, "mA", [1, 2, 3, 4, 5], "MKTVL")
        rb = _write(root, "mB", [1, 2, 3, 4, 5], "MKTVL")
        res = ra.align(rb)
        assert len(res.rows_a) == len(res.rows_b) == 5
        assert abs(res.coverage - 1.0) < 1e-9
        assert res.dropped["n_seq_checked"] == 5
        assert res.dropped["n_seq_mismatch"] == 0


def test_partial_overlap_with_matching_sequence_keeps_coverage_reporting():
    # M-S8 coverage reporting must stay intact alongside the new assertion.
    with tempfile.TemporaryDirectory() as root:
        ra = _write(root, "mA", [1, 2, 3, 4], "MKTV")
        rb = _write(root, "mB", [2, 3, 4, 5], "KTVL")  # residue 2->K,3->T,4->V agree; 1,5 unmatched
        res = ra.align(rb)
        assert len(res.rows_a) == 3            # residues 2,3,4 matched
        assert abs(res.coverage - 3.0 / 5.0) < 1e-9   # union {1,2,3,4,5}
        assert res.dropped["n_seq_mismatch"] == 0
        assert res.dropped["crop"] == 2        # resi 1 (A-only) and resi 5 (B-only)


def test_unknown_sequence_is_not_asserted_against():
    # One side carries no sequence (""): the assertion is skipped, not tripped -- this is what keeps
    # synthetic / sequence-free caches (and the current ext-smoke align) working.
    with tempfile.TemporaryDirectory() as root:
        ra = _write(root, "mA", [1, 2, 3], "MKT")
        rb = _write(root, "mB", [1, 2, 3], ["", "", ""])
        res = ra.align(rb)
        assert len(res.rows_a) == 3
        assert res.dropped["n_seq_checked"] == 0
        assert res.dropped["n_seq_mismatch"] == 0


def test_require_sequence_identity_false_reports_instead_of_raising():
    with tempfile.TemporaryDirectory() as root:
        ra = _write(root, "mA", [1, 2, 3], "MKT")
        rb = _write(root, "mB", [1, 2, 3], "KTV")
        res = ra.align(rb, require_sequence_identity=False)
        assert res.dropped["n_seq_mismatch"] == 3  # surfaced, not raised


def test_token_map_sequence_flows_through_rows_from_run_into_meta():
    # This is the path the ESM3 adapter uses: a trivial (1..n) token map that nonetheless carries
    # the known input sequence, so a downstream join is sequence-checkable (M6 requirement 3).
    tm = TokenMap.trivial(4, seq="MKTV")
    assert tm.aa == ["M", "K", "T", "V"]
    out = RunOutput(model="x", n_tokens=4, tokens=tm, single={0: np.zeros((4, 2), np.float32)})
    _single, _pair, meta = rows_from_run(out)
    assert [r["aa"] for r in meta] == ["M", "K", "T", "V"]
