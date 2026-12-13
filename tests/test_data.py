#!/usr/bin/env python3
"""Unit tests for epistemic_geometry.data (cache, splits, ground_truth, targets).

Pure numpy + pandas/pyarrow; no torch / structure libs. Tiny + fast. Runnable with pytest or
directly (``python3 tests/test_data.py``).
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from epistemic_geometry.util import MATH, STORE  # noqa: E402
from epistemic_geometry.data import (  # noqa: E402
    CacheReader, CacheWriter, SplitSpec, TargetSpec, REGISTRY,
    freeze_split, SplitManifest, phi_psi, helix_phase, contacts,
    rel_sasa, secondary_structure,
)


# --------------------------------------------------------------------------- #
# cache: round-trip (fp16 stored, math-precision returned), meta, MANIFEST sha256
# --------------------------------------------------------------------------- #
def _tiny_cache(root, with_pairs=False):
    layers = [0, 2]
    d_single, d_pair = 4, 3
    w = CacheWriter(root, "synth", d_single=d_single, d_pair=(d_pair if with_pairs else None),
                    layers=layers)
    rng = np.random.default_rng(0)
    originals = {}
    # chain A: 3 residues, two flagged interface (-> 1 interface pair)
    metaA = [
        {"auth_resi": 10, "token_index": 1, "cluster_id": "c1", "split_tag": "train",
         "is_interface": True, "category_region": "core", "score__synth__plddt": 0.9, "phi": None},
        {"auth_resi": 11, "token_index": 2, "cluster_id": "c1", "split_tag": "train",
         "is_interface": True, "category_region": "core", "score__synth__plddt": 0.8, "phi": -1.1},
        {"auth_resi": 12, "token_index": 3, "cluster_id": "c1", "split_tag": "train",
         "is_interface": False, "category_region": "loop", "score__synth__plddt": 0.3, "phi": -1.0},
    ]
    singleA = {l: rng.standard_normal((3, d_single)).astype(np.float32) for l in layers}
    pairsA = {l: rng.standard_normal((1, d_pair)).astype(np.float32) for l in layers} if with_pairs else None
    w.add_chain("A", None, singleA, pairsA, metaA)
    originals["A"] = singleA
    # chain B: 2 residues, test split, one with a ligand flag
    metaB = [
        {"auth_resi": 5, "token_index": 1, "cluster_id": "c2", "split_tag": "test",
         "is_interface": False, "is_ligand": True, "score__synth__plddt": 0.5},
        {"auth_resi": 6, "token_index": 2, "cluster_id": "c2", "split_tag": "test",
         "is_interface": False, "score__synth__plddt": 0.7},
    ]
    singleB = {l: rng.standard_normal((2, d_single)).astype(np.float32) for l in layers}
    w.add_chain("B", None, singleB, None, metaB)
    originals["B"] = singleB
    manifest = w.finalize(split_hash="deadbeef", code_sha="cafe1234")
    return manifest, originals, layers, d_single


def test_cache_roundtrip_fp16_stored_math_returned():
    with tempfile.TemporaryDirectory() as root:
        manifest, originals, layers, d_single = _tiny_cache(root)
        # fp16 ON DISK
        raw = np.load(os.path.join(root, "synth", "single", "layer_0.f16.npy"))
        assert raw.dtype == STORE == np.float16

        r = CacheReader(root, "synth")
        assert r.layers() == layers
        acts, meta = r.read_single(0)
        # read returns math precision via as_math (util.MATH == float64), NOT fp16
        assert acts.dtype == MATH
        assert acts.dtype != STORE
        assert acts.shape == (5, d_single)

        # values survive the fp16 round-trip within fp16 tolerance
        expected = np.concatenate([originals["A"][0], originals["B"][0]], axis=0)
        assert np.allclose(acts, expected, atol=1e-2)

        # meta columns: identity + provenance-stamped score + category_*
        for col in ["global_row_index", "model", "chain_id", "auth_resi", "insertion_code",
                    "token_index", "cluster_id", "split_tag", "is_ligand", "is_modified"]:
            assert col in meta.columns, col
        assert "score__synth__plddt" in meta.columns
        assert any(c.startswith("category_") for c in meta.columns)
        assert list(meta["model"].unique()) == ["synth"]

        # split_tag selection
        acts_te, meta_te = r.read_single(0, split_tag="test")
        assert acts_te.shape[0] == 2 and set(meta_te["chain_id"]) == {"B"}

        # rows= selection preserves requested order
        acts_sel, meta_sel = r.read_single(2, rows=[3, 0])
        assert list(meta_sel["global_row_index"]) == [3, 0]

        # MANIFEST sha256 present and correct for at least one file
        assert "sha256" in manifest and manifest["sha256"]
        assert manifest["split_hash"] == "deadbeef" and manifest["code_sha"] == "cafe1234"
        import hashlib
        rel = "meta.parquet"
        with open(os.path.join(root, "synth", rel), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        assert manifest["sha256"][rel] == digest


def test_cache_pair_store_interface_subset():
    with tempfile.TemporaryDirectory() as root:
        _tiny_cache(root, with_pairs=True)
        r = CacheReader(root, "synth")
        acts, idx = r.iter_pairs(0)
        # chain A had 2 interface residues -> exactly 1 i<j pair; chain B contributed none
        assert acts.shape[0] == 1 and list(idx.columns) == ["row_i", "row_j"]
        assert int(idx.iloc[0]["row_i"]) == 0 and int(idx.iloc[0]["row_j"]) == 1
        assert acts.dtype == MATH


# --------------------------------------------------------------------------- #
# splits: determinism, cluster-disjoint, stable hash, JSON round-trip, time holdout
# --------------------------------------------------------------------------- #
def _split_items():
    items = []
    # 6 clusters, 2 items each; dates straddle a cutoff
    for c in range(6):
        for k in range(2):
            items.append({
                "id": f"dom{c}_{k}",
                "cluster_id": f"cl{c}",
                "date": "2024-01-01" if c < 3 else "2026-06-01",
                "cw_candidate": (c in (4, 5)),      # confidently-wrong flag on annotation
                "n_eff": 100 + c,                   # a recorded covariate
            })
    return items


def test_freeze_split_determinism_and_disjoint():
    spec = SplitSpec(name="stab_v1", method="cath_domain",
                     params={"train_frac": 0.6, "val_frac": 0.2, "test_frac": 0.2,
                             "covariates": ["n_eff"]},
                     identity_threshold=0.3)
    items = _split_items()
    m1 = freeze_split(spec, items)
    m2 = freeze_split(spec, items)
    assert m1.content_sha256 == m2.content_sha256
    assert m1.assignments == m2.assignments
    assert m1.verify()

    # every item in a cluster shares a split (cluster-level assignment)
    by_cluster = {}
    for it in items:
        by_cluster.setdefault(it["cluster_id"], set()).add(m1.assignments[it["id"]])
    assert all(len(s) == 1 for s in by_cluster.values())

    # train / test clusters are disjoint
    train_cl = {it["cluster_id"] for it in items if m1.assignments[it["id"]] == "train"}
    test_cl = {it["cluster_id"] for it in items if m1.assignments[it["id"]] == "test"}
    assert train_cl.isdisjoint(test_cl)

    # cw_slice counts recorded (the 2 flagged clusters => 4 flagged items across splits)
    assert m1.cw_slice_counts["total"] == 4
    assert m1.cw_slice_counts["config"]["field"] == "cw_candidate"

    # JSON round-trip keeps the hash
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "split.json")
        m1.write(p)
        m3 = SplitManifest.read(p)
        assert m3.content_sha256 == m1.content_sha256
        assert m3.assignments == m1.assignments


def test_freeze_split_time_holdout_post_cutoff_to_test():
    spec = SplitSpec(name="struct_time", method="mmseqs_time",
                     params={"train_frac": 0.8, "val_frac": 0.2, "test_frac": 0.0},
                     identity_threshold=0.3, time_cutoff="2025-01-01")
    items = _split_items()
    m = freeze_split(spec, items)
    # pre-cutoff clusters (c0-2) never land in test; post-cutoff clusters (c3-5) all do
    for it in items:
        if it["date"] < "2025-01-01":
            assert m.assignments[it["id"]] in ("train", "val")
        else:
            assert m.assignments[it["id"]] == "test"


def test_freeze_split_rejects_model_score_axis():
    spec = SplitSpec(name="bad", method="cath_domain",
                     params={"cluster_field": "score__boltz2__plddt"})
    try:
        freeze_split(spec, _split_items())
        assert False, "expected ValueError for model-score split axis"
    except ValueError as e:
        assert "model score" in str(e).lower()


# --------------------------------------------------------------------------- #
# cache.align: coverage report on a toy mismatch
# --------------------------------------------------------------------------- #
def test_align_coverage_and_dropped():
    with tempfile.TemporaryDirectory() as root:
        layers = [0]
        # cache a: residues (chain X) resi 1,2,3
        wa = CacheWriter(root, "mA", d_single=2, d_pair=None, layers=layers)
        metaA = [{"auth_resi": i, "token_index": i, "insertion_code": ""} for i in (1, 2, 3)]
        wa.add_chain("X", None, {0: np.zeros((3, 2), np.float32)}, None, metaA)
        wa.finalize("s", "c")
        # cache b: residues resi 2,3 plus a ligand row resi 99 -> resi 1 missing (crop), 99 ligand
        wb = CacheWriter(root, "mB", d_single=2, d_pair=None, layers=layers)
        metaB = [
            {"auth_resi": 2, "token_index": 1, "insertion_code": ""},
            {"auth_resi": 3, "token_index": 2, "insertion_code": ""},
            {"auth_resi": 99, "token_index": 3, "insertion_code": "", "is_ligand": True},
        ]
        wb.add_chain("X", None, {0: np.zeros((3, 2), np.float32)}, None, metaB)
        wb.finalize("s", "c")

        ra, rb = CacheReader(root, "mA"), CacheReader(root, "mB")
        res = ra.align(rb)
        # common residues are (X,2,"") and (X,3,"") -> 2 matched, aligned & equal length
        assert len(res.rows_a) == len(res.rows_b) == 2
        # union = {1,2,3,99} = 4 ; coverage = 2/4 = 0.5
        assert abs(res.coverage - 0.5) < 1e-9
        assert res.dropped["a_only"] == 1 and res.dropped["b_only"] == 1
        assert res.dropped["crop"] == 1      # resi 1 only in A -> cropped
        assert res.dropped["ligand"] == 1    # resi 99 only in B, flagged ligand
        assert res.dropped["n_common"] == 2


# --------------------------------------------------------------------------- #
# ground_truth: helix_phase correctness, phi_psi math, contacts, NotImplemented stubs
# --------------------------------------------------------------------------- #
def test_helix_phase_correctness():
    i = np.arange(5)
    hp = helix_phase(i)  # default 3.6 res/turn, phase0=0
    expected = (2 * np.pi * i / 3.6 + np.pi) % (2 * np.pi) - np.pi
    assert np.allclose(hp, expected)
    # consecutive residues advance ~100 deg (= 2*pi/3.6)
    step = np.angle(np.exp(1j * (hp[1] - hp[0])))
    assert abs(step - np.deg2rad(100.0)) < 1e-6
    # phase returns to baseline after 3.6 residues (wrap closure)
    assert abs(np.angle(np.exp(1j * (helix_phase(3.6) - helix_phase(0.0))))) < 1e-9


def test_phi_psi_known_dihedral():
    # psi[0] = dihedral(N0, CA0, C0, N1); arrange points so it is exactly pi (planar trans)
    N = np.array([[0.0, 1.0, 0.0], [1.0, -1.0, 0.0]])
    CA = np.array([[0.0, 0.0, 0.0], [2.0, -1.0, 0.0]])
    C = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    out = phi_psi({"N": N, "CA": CA, "C": C})
    assert out.shape == (2, 2)
    assert np.isnan(out[0, 0])        # phi undefined at first residue
    assert np.isnan(out[1, 1])        # psi undefined at last residue
    assert abs(abs(out[0, 1]) - np.pi) < 1e-6


def test_contacts_distance_threshold():
    ca = np.array([[0.0, 0, 0], [3.0, 0, 0], [20.0, 0, 0]])  # 0-1 close, 2 far
    cm = contacts(ca, threshold=8.0, min_seq_sep=1)
    assert cm[0, 1] and cm[1, 0]
    assert not cm[0, 2] and not cm[1, 2]
    assert not cm[0, 0]               # diagonal excluded


def test_rel_sasa_normalisation_and_stub():
    # pure-math normalisation against Tien max ASA
    rs = rel_sasa(sasa=[64.5, 120.0], resnames=["ALA", "LEU"])
    assert abs(rs[0] - 64.5 / 129.0) < 1e-9
    assert abs(rs[1] - 120.0 / 201.0) < 1e-9
    # structure path raises NotImplementedError naming the dependency
    try:
        rel_sasa(structure=object())
        assert False, "expected NotImplementedError"
    except NotImplementedError as e:
        assert "freesasa" in str(e).lower()


def test_secondary_structure_requires_dssp():
    try:
        secondary_structure(structure=object())
        assert False, "expected NotImplementedError"
    except NotImplementedError as e:
        assert "dssp" in str(e).lower()
    # coarse rama path works with phi/psi
    ss = secondary_structure(phi=np.array([-1.0]), psi=np.array([-0.8]), scheme="rama")
    assert ss.tolist() == ["H"]


# --------------------------------------------------------------------------- #
# targets REGISTRY sanity
# --------------------------------------------------------------------------- #
def test_targets_registry_sanity():
    required = ["phi_psi", "helix_phase", "rel_sasa", "kd", "stability_dg", "bsa",
                "plddt", "ptm", "iptm", "pae", "ipsae", "affinity"]
    for name in required:
        assert name in REGISTRY, name
        assert REGISTRY[name].name == name

    assert REGISTRY["phi_psi"].isometry == "torus"
    assert REGISTRY["helix_phase"].isometry == "circle"
    assert REGISTRY["rel_sasa"].isometry == "none" and REGISTRY["rel_sasa"].family == "real"
    assert REGISTRY["kd"].isometry == "monotone"
    assert REGISTRY["stability_dg"].isometry == "monotone"
    assert REGISTRY["bsa"].isometry == "none"

    for ms in ["plddt", "ptm", "iptm", "pae", "ipsae", "affinity"]:
        spec = REGISTRY[ms]
        assert spec.family == "model_score"
        assert spec.producing_model                     # must be set
        assert spec.is_model_score
        assert spec.score_column() == f"score__{spec.producing_model}__{ms}"

    # real targets never carry a producing model
    for name in ["phi_psi", "helix_phase", "rel_sasa", "kd", "stability_dg", "bsa"]:
        assert REGISTRY[name].family == "real"
        assert REGISTRY[name].producing_model is None

    # construction invariants are enforced
    try:
        TargetSpec("x", "model_score", "global", "none", None)
        assert False, "expected ValueError (model_score needs producing_model)"
    except ValueError:
        pass


# --------------------------------------------------------------------------- #
# cache.align: the #1 silent-killer join — ligand explosion + insertion code + chain break.
# Asserts nothing is silently mis-joined and coverage/dropped are honest (plumbing #1, M-S8).
# --------------------------------------------------------------------------- #
def test_align_ligand_insertion_chainbreak_no_misjoin():
    with tempfile.TemporaryDirectory() as root:
        layers = [0]
        # cache mA: chain A with an INSERTION code (10 and 10A), a CHAIN BREAK (11 -> 20, 12..19
        # missing density), and a MODIFIED residue (30). No ligands.
        wa = CacheWriter(root, "mA", d_single=2, d_pair=None, layers=layers)
        metaA = [
            {"auth_resi": 10, "insertion_code": "",  "token_index": 0},
            {"auth_resi": 10, "insertion_code": "A", "token_index": 1},  # insertion
            {"auth_resi": 11, "insertion_code": "",  "token_index": 2},
            {"auth_resi": 20, "insertion_code": "",  "token_index": 3},  # after a chain break
            {"auth_resi": 30, "insertion_code": "",  "token_index": 4, "is_modified": True},
        ]
        wa.add_chain("A", None, {0: np.zeros((5, 2), np.float32)}, None, metaA)
        wa.finalize("split_a", "code_a")

        # cache mB: same protein residues EXCEPT 20 is cropped out; same modified residue 30; PLUS a
        # ligand (chain L, resi 1) that EXPLODES into 3 atom rows all sharing key (L,1,"").
        wb = CacheWriter(root, "mB", d_single=2, d_pair=None, layers=layers)
        metaB = [
            {"auth_resi": 10, "insertion_code": "",  "token_index": 0},
            {"auth_resi": 10, "insertion_code": "A", "token_index": 1},
            {"auth_resi": 11, "insertion_code": "",  "token_index": 2},
            {"auth_resi": 30, "insertion_code": "",  "token_index": 3, "is_modified": True},
        ]
        wb.add_chain("A", None, {0: np.zeros((4, 2), np.float32)}, None, metaB)
        ligB = [
            {"auth_resi": 1, "insertion_code": "", "token_index": 0, "is_ligand": True},
            {"auth_resi": 1, "insertion_code": "", "token_index": 1, "is_ligand": True},  # atom 2
            {"auth_resi": 1, "insertion_code": "", "token_index": 2, "is_ligand": True},  # atom 3
        ]
        wb.add_chain("L", None, {0: np.zeros((3, 2), np.float32)}, None, ligB)
        wb.finalize("split_b", "code_b")

        ra, rb = CacheReader(root, "mA"), CacheReader(root, "mB")
        res = ra.align(rb)

        # exactly 3 polymer residues match: 10(""), 10("A"), 11 — insertion 10A is NOT collapsed
        assert len(res.rows_a) == len(res.rows_b) == 3
        ma, mb = ra.meta().set_index("global_row_index"), rb.meta().set_index("global_row_index")
        matched_a = ma.loc[list(res.rows_a)]
        matched_b = mb.loc[list(res.rows_b)]
        assert list(matched_a["auth_resi"]) == [10, 10, 11]
        assert list(matched_a["insertion_code"]) == ["", "A", ""]
        # the aligned pair is residue-for-residue identical (no mis-join)
        assert list(matched_a["auth_resi"]) == list(matched_b["auth_resi"])
        assert list(matched_a["insertion_code"]) == list(matched_b["insertion_code"])
        # no ligand/modified row leaked into the matched set
        assert not matched_b["is_ligand"].any() and not matched_b["is_modified"].any()
        assert not matched_a["is_modified"].any()

        # coverage honesty: union of all keys = {10, 10A, 11, 20, 30, (L,1)} = 6 ; matched = 3
        assert abs(res.coverage - 0.5) < 1e-9
        d = res.dropped
        assert d["crop"] == 1       # resi 20 present only in A (chain-break / crop)
        assert d["modified"] == 1   # resi 30 modified on both sides -> never matched
        assert d["ligand"] == 1     # the ligand key (3 atom rows) reported once, never matched
        assert d["ambiguous"] == 0
        assert d["a_only"] == 1 and d["b_only"] == 1
        assert d["n_common"] == 3


def test_align_duplicate_polymer_key_is_ambiguous_not_silently_matched():
    """A buggy token map that assigns one (chain,resi,ins) to two polymer rows must be REPORTED
    ambiguous and refused from the match — never silently first-matched (nothing mis-joined)."""
    with tempfile.TemporaryDirectory() as root:
        layers = [0]
        wc = CacheWriter(root, "mC", d_single=2, d_pair=None, layers=layers)
        metaC = [  # duplicate polymer key (A,5,"") on two distinct rows
            {"auth_resi": 5, "insertion_code": "", "token_index": 0},
            {"auth_resi": 5, "insertion_code": "", "token_index": 1},
        ]
        wc.add_chain("A", None, {0: np.zeros((2, 2), np.float32)}, None, metaC)
        wc.finalize("s", "c")
        wd = CacheWriter(root, "mD", d_single=2, d_pair=None, layers=layers)
        wd.add_chain("A", None, {0: np.zeros((1, 2), np.float32)},
                     None, [{"auth_resi": 5, "insertion_code": "", "token_index": 0}])
        wd.finalize("s", "c")

        res = CacheReader(root, "mC").align(CacheReader(root, "mD"))
        assert len(res.rows_a) == 0            # ambiguous key refused from the match
        assert res.dropped["ambiguous"] == 1
        assert abs(res.coverage - 0.0) < 1e-9


# --------------------------------------------------------------------------- #
# split-before-anything: finalize refuses a cache with no frozen split hash (plumbing #4/#8)
# --------------------------------------------------------------------------- #
def test_finalize_requires_split_hash_and_code_sha():
    with tempfile.TemporaryDirectory() as root:
        for bad in ("", "   ", None):
            w = CacheWriter(root, "m", d_single=2, d_pair=None, layers=[0])
            w.add_chain("A", None, {0: np.zeros((1, 2), np.float32)}, None,
                        [{"auth_resi": 1, "token_index": 0}])
            try:
                w.finalize(split_hash=bad, code_sha="c")
                assert False, f"expected ValueError for split_hash={bad!r}"
            except ValueError as e:
                assert "split" in str(e).lower()
        # and a missing code_sha is refused too (complete run metadata)
        w = CacheWriter(root, "m2", d_single=2, d_pair=None, layers=[0])
        w.add_chain("A", None, {0: np.zeros((1, 2), np.float32)}, None,
                    [{"auth_resi": 1, "token_index": 0}])
        try:
            w.finalize(split_hash="ok", code_sha="")
            assert False, "expected ValueError for empty code_sha"
        except ValueError as e:
            assert "code_sha" in str(e).lower()


# --------------------------------------------------------------------------- #
# determinism + integrity: re-cache reproduces byte-identical data; MANIFEST sha256 is a real gate
# --------------------------------------------------------------------------- #
def _det_cache(root, model):
    w = CacheWriter(root, model, d_single=4, d_pair=None, layers=[0, 2])
    rng = np.random.default_rng(12345)  # fixed -> identical arrays on every call
    meta = [{"auth_resi": i, "token_index": i, "cluster_id": "c1", "split_tag": "train"}
            for i in range(1, 6)]
    single = {l: rng.standard_normal((5, 4)).astype(np.float32) for l in (0, 2)}
    w.add_chain("A", None, single, None, meta)
    return w.finalize("splithash", "codesha")


def test_deterministic_recache_reproduces_sha256():
    with tempfile.TemporaryDirectory() as r1, tempfile.TemporaryDirectory() as r2:
        m1 = _det_cache(r1, "m")
        m2 = _det_cache(r2, "m")
        # the fp16 layer memmaps re-cache to byte-identical files (determinism gate, plumbing #8)
        for rel in ["single/layer_0.f16.npy", "single/layer_2.f16.npy"]:
            assert m1["sha256"][rel] == m2["sha256"][rel], rel
            import hashlib
            with open(os.path.join(r1, "m", rel), "rb") as f:
                assert hashlib.sha256(f.read()).hexdigest() == m1["sha256"][rel]
        # read-back values are identical across the two independent caches
        a1, _ = CacheReader(r1, "m").read_single(0)
        a2, _ = CacheReader(r2, "m").read_single(0)
        assert np.array_equal(a1, a2)


def test_cache_verify_integrity_detects_tamper():
    with tempfile.TemporaryDirectory() as root:
        _det_cache(root, "m")
        r = CacheReader(root, "m")
        assert r.verify_integrity() is True
        # tamper with a stored file -> integrity check must catch it (never silent)
        victim = os.path.join(root, "m", "single", "layer_0.f16.npy")
        with open(victim, "ab") as f:
            f.write(b"\x00\x00")
        try:
            CacheReader(root, "m").verify_integrity()
            assert False, "expected ValueError on tampered cache"
        except ValueError as e:
            assert "sha256" in str(e).lower() or "integrity" in str(e).lower()


# --------------------------------------------------------------------------- #
# M-H1 leakage lint: a model score may never be a split, covariate, OR facet/category
# --------------------------------------------------------------------------- #
def test_freeze_split_rejects_model_score_covariate_and_facet():
    base = {"train_frac": 0.6, "val_frac": 0.2, "test_frac": 0.2}
    # model-score covariate (provenance-stamped column) is refused
    spec_cov = SplitSpec(name="c", method="cath_domain",
                         params={**base, "covariates": ["n_eff", "score__boltz2__plddt"]})
    try:
        freeze_split(spec_cov, _split_items())
        assert False, "expected ValueError for model-score covariate"
    except ValueError as e:
        assert "covariate" in str(e).lower() and "model score" in str(e).lower()
    # model-score facet/category is refused (categories come from annotation, never a model output)
    spec_fac = SplitSpec(name="f", method="cath_domain",
                         params={**base, "facets": ["plddt"]})
    try:
        freeze_split(spec_fac, _split_items())
        assert False, "expected ValueError for model-score facet"
    except ValueError as e:
        assert "facet" in str(e).lower()
    # the ESM3 structure-token entropy counts as a model score too (M6)
    spec_ent = SplitSpec(name="e", method="cath_domain",
                         params={**base, "covariates": ["struct_entropy"]})
    try:
        freeze_split(spec_ent, _split_items())
        assert False, "expected ValueError for struct_entropy covariate"
    except ValueError:
        pass
    # a legitimate (non-score) covariate/facet is accepted
    ok = SplitSpec(name="ok", method="cath_domain",
                   params={**base, "covariates": ["n_eff"], "facets": ["cath_class"]})
    assert freeze_split(ok, _split_items()).verify()


# --------------------------------------------------------------------------- #
# M6: BOTH ESM3 confidence signals round-trip through the cache with provenance, usable as `c`
# --------------------------------------------------------------------------- #
def test_esm3_both_confidence_signals_provenance_roundtrip():
    with tempfile.TemporaryDirectory() as root:
        w = CacheWriter(root, "esm3", d_single=2, d_pair=None, layers=[0])
        meta = [
            {"auth_resi": 1, "token_index": 0, "split_tag": "test",
             "score__esm3__plddt": 0.91, "score__esm3__struct_entropy": 0.12},
            {"auth_resi": 2, "token_index": 1, "split_tag": "test",
             "score__esm3__plddt": 0.40, "score__esm3__struct_entropy": 1.80},
        ]
        w.add_chain("A", None, {0: np.zeros((2, 2), np.float32)}, None, meta)
        w.finalize("s", "c")
        meta_df = CacheReader(root, "esm3").meta()
        # BOTH provenance-stamped confidence columns survive (M6)
        assert "score__esm3__plddt" in meta_df.columns
        assert "score__esm3__struct_entropy" in meta_df.columns
        assert abs(meta_df["score__esm3__struct_entropy"].iloc[1] - 1.80) < 1e-6

        # and the registry can name entropy as a confidence target `c` with correct provenance
        ent = REGISTRY["struct_entropy"]
        assert ent.family == "model_score" and ent.is_model_score
        assert ent.producing_model == "esm3"
        assert ent.score_column() == "score__esm3__struct_entropy"
        assert "plddt" in REGISTRY  # the first ESM3 confidence signal is nameable too


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
