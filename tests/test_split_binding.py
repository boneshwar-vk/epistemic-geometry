"""M1 regression: the split-hash gate must BIND at fit time (leakage safety).

The review found the gate decorative: no analysis verb cross-checked the cache's recorded
``split_hash`` against the frozen split, and an absent split silently proceeded. These tests pin:

  * an UNVERIFIABLE split (no split_path) is REFUSED, not silently run;
  * a cache recording NO split_hash is refused;
  * a MISMATCHED split hash raises BEFORE any fit (a reader whose read is touched would blow a
    different error -- the binding error must come first);
  * a MATCHING split hash proceeds;
  * end-to-end through the real ``eg-sweep`` CLI verb: mismatch raises, match proceeds.
"""
import json
import os
import tempfile

import numpy as np
import pytest

from epistemic_geometry.cli._runner import assert_caches_under_split
from epistemic_geometry.cli.main import main
from epistemic_geometry.data.cache import CacheReader, CacheWriter, rows_from_run
from epistemic_geometry.data.splits import SplitSpec, freeze_split
from epistemic_geometry.models.synthetic import SyntheticAdapter


class _FakeReader:
    """A cache stand-in whose only legitimate read is ``.manifest``. Any fit-time read (meta /
    read_single) raises AssertionError, so if the split binding does its job those are never hit."""

    def __init__(self, split_hash):
        self.manifest = {"layers": [0, 1]}
        if split_hash is not None:
            self.manifest["split_hash"] = split_hash

    def read_single(self, *a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("read_single reached -- a fit happened BEFORE the split binding")

    def meta(self):  # pragma: no cover - must never be reached
        raise AssertionError("meta reached -- a fit happened BEFORE the split binding")


# --------------------------------------------------------------------------- #
# unit: the binding primitive
# --------------------------------------------------------------------------- #
def test_absent_frozen_split_is_refused_not_silent():
    with pytest.raises(ValueError) as e:
        assert_caches_under_split({"m": _FakeReader("abc")}, frozen_split_hash=None,
                                  split_path=None, analysis_split="s")
    assert "M1" in str(e.value) and "split_path" in str(e.value)


def test_cache_missing_recorded_split_hash_is_refused():
    with pytest.raises(ValueError) as e:
        assert_caches_under_split({"m": _FakeReader(None)}, frozen_split_hash="abc",
                                  split_path="/x.json", analysis_split="s")
    assert "no split_hash" in str(e.value)


def test_mismatched_split_hash_raises_before_any_fit():
    # The fake reader's meta/read_single raise AssertionError. A ValueError (the binding) proves the
    # refusal happened before anything was read/fit.
    with pytest.raises(ValueError) as e:
        assert_caches_under_split({"m": _FakeReader("HASH_1")}, frozen_split_hash="HASH_2",
                                  split_path="/split.json", analysis_split="s")
    msg = str(e.value)
    assert "HASH_1" in msg and "HASH_2" in msg and "binding FAILED" in msg


def test_matching_split_hash_proceeds():
    # Returns None, raises nothing.
    assert assert_caches_under_split({"m": _FakeReader("SAME")}, frozen_split_hash="SAME",
                                     split_path="/split.json", analysis_split="s") is None


# --------------------------------------------------------------------------- #
# end-to-end: the real eg-sweep CLI verb enforces the binding
# --------------------------------------------------------------------------- #
def _build_cache(root, name, split_hash, manifest, n_clusters=8):
    ad = SyntheticAdapter(n_layers=5, d_single=16, truth_layer=1, score_layer=3, seed=0, name=name)
    out = ad.run({"n_tokens": 160})
    a = out.truth["theta1"]
    conf = np.asarray(out.scores["synth_score"])
    out.scores = {"plddt": conf}
    single, pair, meta = rows_from_run(out, ground_truth={"helix_phase": a})
    for i, r in enumerate(meta):
        cl = f"cl{i % n_clusters}"
        r["cluster_id"] = cl
        r["split_tag"] = manifest.assignments[cl]
        r["score__scorer__conf"] = float(conf[i])
    w = CacheWriter(root, name, d_single=ad.d_single, d_pair=None, layers=ad.layers())
    w.add_chain("A", None, single, pair, meta)
    w.finalize(split_hash, "testcode")
    return CacheReader(root, name)


def _freeze(name, n_clusters=8):
    items = [{"id": f"cl{c}", "cluster_id": f"cl{c}"} for c in range(n_clusters)]
    spec = SplitSpec(name=name, method="mmseqs_time",
                     params={"train_frac": 0.6, "val_frac": 0.0, "test_frac": 0.4})
    return freeze_split(spec, items)


def _write_cfg(path, root, model, split_path, split_label):
    cfg = {
        "caches": {"root": root, "models": [model]},
        "targets": [
            {"name": "helix_phase", "family": "real", "level": "residue", "isometry": "circle"},
            {"name": "conf", "family": "model_score", "level": "residue", "isometry": "monotone",
             "producing_model": "scorer"},
        ],
        "split": split_label,
        "split_path": split_path,
        "bootstrap": 40,
        "nulls": 3,
    }
    with open(path, "w") as f:
        json.dump(cfg, f)
    return path


def test_cli_sweep_refuses_cache_built_under_a_different_split():
    with tempfile.TemporaryDirectory() as root:
        man_a = _freeze("splitA")
        man_b = _freeze("splitB")  # different name -> different content hash
        assert man_a.content_sha256 != man_b.content_sha256
        # cache built under split A; we will analyse it pointing at split B -> must refuse.
        _build_cache(root, "m", man_a.content_sha256, man_a)
        split_b_path = os.path.join(root, "splitB.json")
        man_b.write(split_b_path)
        cfg_path = os.path.join(root, "sweep.json")
        _write_cfg(cfg_path, root, "m", split_b_path, "splitB")
        with pytest.raises(ValueError) as e:
            main(["sweep", "-c", cfg_path, "--results-root", os.path.join(root, "res")])
        msg = str(e.value)
        assert "binding FAILED" in msg and man_a.content_sha256 in msg and \
            man_b.content_sha256 in msg


def test_cli_sweep_refuses_when_no_split_path_given():
    with tempfile.TemporaryDirectory() as root:
        man_a = _freeze("splitA")
        _build_cache(root, "m", man_a.content_sha256, man_a)
        cfg_path = os.path.join(root, "sweep.json")
        # no split_path at all -> unverifiable -> refuse.
        _write_cfg(cfg_path, root, "m", None, "splitA")
        cfg = json.load(open(cfg_path))
        del cfg["split_path"]
        json.dump(cfg, open(cfg_path, "w"))
        with pytest.raises(ValueError) as e:
            main(["sweep", "-c", cfg_path, "--results-root", os.path.join(root, "res")])
        assert "M1" in str(e.value)


def test_cli_sweep_proceeds_when_hash_matches():
    with tempfile.TemporaryDirectory() as root:
        man_a = _freeze("splitA")
        _build_cache(root, "m", man_a.content_sha256, man_a)
        split_a_path = os.path.join(root, "splitA.json")
        man_a.write(split_a_path)
        cfg_path = os.path.join(root, "sweep.json")
        _write_cfg(cfg_path, root, "m", split_a_path, "splitA")
        # matching hash -> the verb runs to completion and returns 0 (no raise).
        rc = main(["sweep", "-c", cfg_path, "--results-root", os.path.join(root, "res")])
        assert rc == 0
