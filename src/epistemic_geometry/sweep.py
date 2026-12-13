"""sweep: the (model x target x category x split x seed) localization/Delta-ell engine.

This is the top-layer loop that ties the Plan-1 pipeline together. It does NOT re-implement any
probe, metric, or control -- it orchestrates the pieces each team built:

  * for every LEGAL cell it calls ``probes.localization_atlas`` (which already greys out
    low-prominence / non-decodable curves and wires the beat-nuisance-and-random-init GO rule);
  * it derives the headline ``metrics.delta_ell`` (depth*(truth) - depth*(score)) in FRACTIONAL
    depth per (truth, score, model, category, split), so peaks are commensurable across models of
    different layer count;
  * it aggregates across seeds with ``controls.cluster_bootstrap`` (CIs) and applies
    ``controls.correct`` -- Holm to the Delta-ell family (the confirmatory, pre-registered claim)
    and Benjamini-Hochberg to the exploratory per-layer heatmap.

LEGALITY (illegal cells are SKIPPED and recorded, never silently run):

  * ``pair_target_no_pair_rep``  -- a pair-level target on a model with no pair representation.
  * ``score_only_no_activations``-- an activation cell on a score-only model (no activation cache).
  * ``self_score_trivial``       -- a model's OWN score decoded from its OWN activations. This is
    run as a LOCALIZER only (it tells you where the model writes its confidence) but is NEVER a
    reported Delta-ell score target: decoding a model's confidence from the very activations that
    produced it is circular.

Output: a tidy LONG-FORM atlas table (one row per model x target x category x split x seed x layer)
and the derived Delta-ell table (one row per truth x score x model x category x split). Both are
pandas DataFrames; ``SweepResult.write`` persists them as parquet.

Pure numpy + pandas; no torch. Deterministic: seeds flow through ``rng_for`` inside the probes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from epistemic_geometry.controls import cluster_bootstrap, correct
from epistemic_geometry.metrics import delta_ell as _delta_ell
from epistemic_geometry.probes import localization_atlas
from epistemic_geometry.util import frac_depth

__all__ = ["run_sweep", "SweepResult", "DEFAULT_SEEDS", "UNDERPOWERED_MIN"]

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
# A stratum with fewer held-out residues than this is flagged underpowered (not trusted).
UNDERPOWERED_MIN = 40


# --------------------------------------------------------------------------- #
# result container
# --------------------------------------------------------------------------- #
@dataclass
class SweepResult:
    """The sweep's two tidy tables plus the skipped-cell log.

    ``atlas``      long-form per-layer decodability (the heatmap source), BH-corrected.
    ``delta_ell``  the derived Delta-ell per (truth, score, model, category, split), Holm-corrected.
    ``skipped``    one row per illegal cell with its legality reason.
    """

    atlas: pd.DataFrame
    delta_ell: pd.DataFrame
    skipped: pd.DataFrame = field(default_factory=pd.DataFrame)

    def write(self, out_dir: str) -> dict:
        import os
        os.makedirs(out_dir, exist_ok=True)
        paths = {}
        for name, df in (("atlas", self.atlas), ("delta_ell", self.delta_ell),
                         ("skipped", self.skipped)):
            p = os.path.join(out_dir, f"{name}.parquet")
            # parquet needs a non-empty schema; fall back to an empty frame with no columns ok
            df.to_parquet(p, index=False)
            paths[name] = p
        return paths


# --------------------------------------------------------------------------- #
# a category-filtered read-only view over a CacheReader (no probe changes needed)
# --------------------------------------------------------------------------- #
class _CategoryView:
    """Wrap a CacheReader so ``read_single`` / ``meta`` return only one category's rows.

    ``column`` / ``value`` select a facet (e.g. ``category_region == 'core'``). With ``column``
    None the view is a transparent pass-through (the 'all residues' stratum). This lets the sweep
    stratify by category WITHOUT touching ``localization_atlas``.
    """

    def __init__(self, reader, column: str | None = None, value=None):
        self._r = reader
        self._col = column
        self._val = value

    def layers(self):
        return self._r.layers()

    def meta(self):
        m = self._r.meta()
        if self._col is None:
            return m
        return m[m[self._col] == self._val].reset_index(drop=True)

    def read_single(self, layer, split_tag=None, rows=None):
        acts, m = self._r.read_single(layer, split_tag=split_tag, rows=rows)
        if self._col is None:
            return acts, m
        mask = (m[self._col] == self._val).to_numpy()
        return acts[mask], m[mask].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# small stats helpers (reuse cluster_bootstrap for the CI; normal-approx p from its se)
# --------------------------------------------------------------------------- #
def _normal_sf(z: float) -> float:
    """Upper-tail standard-normal survival function via erf (no scipy)."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _seed_bootstrap(values: list[float], seed: int, B: int):
    """CI over seed replicates: each seed is its own cluster, so resampling seeds (with
    replacement) gives the sampling distribution of the across-seed mean. Returns
    ``(estimate, lo, hi, se)`` via ``controls.cluster_bootstrap``.
    """
    vals = np.asarray(values, dtype=float)
    if vals.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    if vals.size == 1:
        v = float(vals[0])
        return v, v, v, 0.0
    clusters = np.arange(vals.size)  # one seed == one cluster
    ci = cluster_bootstrap(lambda idx: float(np.mean(vals[idx])), clusters, seed=seed, B=int(B))
    return ci.estimate, ci.lo, ci.hi, ci.se


def _two_sided_p(est: float, se: float) -> float:
    # A non-finite or zero SE means the (bootstrap) sampling distribution is degenerate -- we
    # CANNOT resolve a p-value, so return NaN. Returning 0.0 here was a silent killer: a collapsed
    # bootstrap SE (e.g. a single test cluster, or an argmax that never moves on resampling) would
    # print as overwhelmingly significant. A NaN p is never counted significant downstream.
    if not np.isfinite(se) or se <= 0 or not np.isfinite(est):
        return float("nan")
    return float(min(1.0, 2.0 * _normal_sf(abs(est) / se)))


def _one_sided_p(est: float, se: float) -> float:
    if not np.isfinite(se) or se <= 0 or not np.isfinite(est):
        return float("nan")
    return float(min(1.0, _normal_sf(est / se)))


# --------------------------------------------------------------------------- #
# legality
# --------------------------------------------------------------------------- #
def _is_probed(reader) -> bool:
    return bool(reader.manifest.get("layers"))


def _has_pair(reader) -> bool:
    return reader.manifest.get("d_pair") is not None and reader.manifest.get("n_pairs", 0) > 0


def _tkey(target) -> str:
    """A UNIQUE sweep key for a target. Two model-score targets can share a name (e.g. the SAME
    score emitted by different models -- each model's own ``plddt``), so model-score targets are
    keyed by their provenance column; real targets by their name. This stops the self-score of one
    model from colliding with another's in the atlas/curves and from leaking into Delta-ell.
    """
    name = getattr(target, "name", str(target))
    if getattr(target, "family", "real") == "model_score":
        pm = getattr(target, "producing_model", None)
        return f"{name}@{pm}"
    return name


def _score_column(target) -> str | None:
    """The provenance-stamped meta column a model-score target reads (or None for a real target)."""
    if getattr(target, "family", "real") != "model_score":
        return None
    if hasattr(target, "score_column"):
        col = target.score_column()
        if col:
            return col
    return f"score__{getattr(target, 'producing_model', 'model')}__{getattr(target, 'name', '')}"


def _legality(reader, target, model_name: str) -> str:
    """Return the legality label of a (reader, target) cell. 'legal', 'self_score_trivial', or a
    skip reason. A ``self_score_trivial`` cell is LEGAL as a localizer but excluded from Delta-ell.
    """
    if not _is_probed(reader):
        return "score_only_no_activations"
    if getattr(target, "level", "residue") == "pair" and not _has_pair(reader):
        return "pair_target_no_pair_rep"
    if getattr(target, "family", "real") == "model_score":
        col = _score_column(target)
        if getattr(target, "producing_model", None) == model_name:
            return "self_score_trivial"
        # a cross-model score whose column is not in THIS cache is not decodable here -> skip.
        if col is not None and col not in reader.meta().columns:
            return "score_column_absent"
    return "legal"


def _category_specs(categories):
    """Normalise the ``categories`` argument to a list of (name, column, value) tuples."""
    if not categories:
        return [("all", None, None)]
    out = []
    for c in categories:
        if c is None:
            out.append(("all", None, None))
        elif isinstance(c, dict):
            out.append((str(c.get("name") or f"{c.get('column')}={c.get('value')}"),
                        c.get("column"), c.get("value")))
        elif isinstance(c, (tuple, list)) and len(c) >= 2:
            name = c[2] if len(c) >= 3 else f"{c[0]}={c[1]}"
            out.append((str(name), c[0], c[1]))
        else:
            out.append((str(c), None, None))
    return out


# --------------------------------------------------------------------------- #
# the sweep
# --------------------------------------------------------------------------- #
def run_sweep(readers: dict, targets: list, *, categories=None, split: str = "default",
              seeds=DEFAULT_SEEDS, layers=None, nulls: int = 20, bootstrap: int = 200,
              underpowered_min: int = UNDERPOWERED_MIN, min_clusters: int = 0,
              boot_seed: int = 12345, out_dir: str | None = None) -> SweepResult:
    """Run the full localization + Delta-ell sweep.

    Parameters
    ----------
    readers : dict[str, CacheReader]      model name -> its activation cache reader.
    targets : list[TargetSpec]            quantities to localize (real truths AND model scores).
    categories : list                     facet strata; each is None / (col, val[, name]) /
                                          {"column", "value", "name"}. Default: one 'all' stratum.
    split : str                           the frozen-split label this sweep ran under (a column).
    seeds : iterable[int]                 fit seeds (the runner passes [0..4]).
    layers : list[int] | None             layers to probe per model (default: all of that model's).
    nulls : int                           label-permutation nulls per layer (random-init control).
    bootstrap : int                       cluster-bootstrap replicates for CIs.
    underpowered_min : int                flag a stratum with fewer held-out residues than this.
    min_clusters : int                    flag a Delta-ell cell with fewer non-redundant held-out
                                          CLUSTERS than this (the honest power unit; residues in a
                                          chain are correlated). 0 disables it (synthetic smoke);
                                          the pre-registered real-data threshold is ~100-150.

    Returns a :class:`SweepResult` (atlas long-form + Delta-ell table + skipped-cell log).
    """
    seeds = [int(s) for s in seeds]
    cats = _category_specs(categories)

    atlas_rows: list[dict] = []
    skipped_rows: list[dict] = []
    # curves[(model, target, category)][seed] = dict(by_layer, greyed, L, prominence, n_test_min)
    curves: dict = {}

    for model_name, reader in readers.items():
        model_layers = layers if layers is not None else list(reader.layers())
        all_layers = list(reader.layers())
        L = (max(all_layers) + 1) if all_layers else 0

        for target in targets:
            tname = getattr(target, "name", str(target))
            tkey = _tkey(target)
            legality = _legality(reader, target, model_name)
            if legality in ("pair_target_no_pair_rep", "score_only_no_activations",
                            "score_column_absent"):
                skipped_rows.append({"model": model_name, "target": tname, "target_key": tkey,
                                     "split": split, "reason": legality})
                continue

            for cat_name, cat_col, cat_val in cats:
                view = _CategoryView(reader, cat_col, cat_val)
                # a category whose column is absent (or empty) is skipped, flagged.
                if cat_col is not None and cat_col not in reader.meta().columns:
                    skipped_rows.append({"model": model_name, "target": tname, "split": split,
                                         "reason": f"category_column_absent:{cat_col}",
                                         "category": cat_name})
                    continue

                for seed in seeds:
                    try:
                        atlas = localization_atlas(view, target, layers=model_layers,
                                                   nulls=nulls, seed=seed)
                    except Exception as exc:  # a degenerate stratum (too few rows) -> skip, flag
                        skipped_rows.append({"model": model_name, "target": tname, "split": split,
                                             "category": cat_name, "seed": seed,
                                             "reason": f"atlas_error:{type(exc).__name__}"})
                        continue

                    any_res = next(iter(atlas.values()))
                    by_layer = dict(any_res.by_layer)
                    n_test_min = min((r.n_test or 0) for r in atlas.values())
                    curves.setdefault((model_name, tkey, cat_name), {})[seed] = {
                        "by_layer": by_layer, "greyed": bool(any_res.greyed), "L": L,
                        "prominence": float(any_res.prominence), "n_test_min": int(n_test_min),
                    }

                    for layer, res in atlas.items():
                        atlas_rows.append({
                            "model": model_name, "target": tname, "target_key": tkey,
                            "target_family": getattr(target, "family", "real"),
                            "isometry": getattr(target, "isometry", "none"),
                            "producing_model": getattr(target, "producing_model", None),
                            "category": cat_name, "split": split, "seed": seed,
                            "layer": int(layer), "n_layers": L,
                            "frac_depth": frac_depth(int(layer), L) if L > 1 else 0.0,
                            "score": float(res.score),
                            "nuisance_score": (None if res.nuisance_score is None
                                               else float(res.nuisance_score)),
                            "random_init_score": (None if res.random_init_score is None
                                                  else float(res.random_init_score)),
                            "prominence": float(res.prominence),
                            "greyed": bool(res.greyed),
                            "go": (None if res.go is None else bool(res.go)),
                            "best_layer": (None if res.best_layer is None else int(res.best_layer)),
                            "depth_star": (None if res.depth is None else float(res.depth)),
                            "n_test": (None if res.n_test is None else int(res.n_test)),
                            "legality": legality,
                            "underpowered": bool((res.n_test or 0) < underpowered_min),
                        })

    atlas_df = pd.DataFrame(atlas_rows)
    skipped_df = pd.DataFrame(skipped_rows)

    # -- aggregate the exploratory heatmap across seeds, BH-correct (score vs random-init) -- #
    atlas_df = _aggregate_and_bh(atlas_df, boot_seed, bootstrap)

    # -- derive the Delta-ell family: point from the atlas curves, CI/p from a genuine RESIDUE-
    #    CLUSTER bootstrap (refit once, re-score on resampled clusters), Holm-correct -- #
    delta_df = _derive_delta_ell(readers, targets, curves, cats, split, seeds[0],
                                 boot_seed, bootstrap, underpowered_min,
                                 layers, nulls, min_clusters=min_clusters)

    result = SweepResult(atlas=atlas_df, delta_ell=delta_df, skipped=skipped_df)
    if out_dir is not None:
        result.write(out_dir)
    return result


def _aggregate_and_bh(atlas_df: pd.DataFrame, boot_seed: int, B: int) -> pd.DataFrame:
    """Add a BH q-value for the exploratory heatmap: per-cell test that decodability beats the
    random-init null, pooled across seeds. ``q_bh`` is added as a per-row column (same value for
    all seeds of a cell); cells with no null default to q=1.
    """
    if atlas_df.empty:
        atlas_df["p_decode"] = []
        atlas_df["q_bh"] = []
        return atlas_df
    # Key on target_key (provenance), NOT the bare target name: the SAME score name emitted by two
    # producers (e.g. plddt@esm3 vs plddt@boltz2) must not be pooled into one BH cell or averaged
    # into one heatmap cell -- that mis-sizes the BH family and reports a blended p for two
    # distinct objects. target_key already disambiguates (sweep.py::_tkey).
    key = ["model", "target_key", "target", "category", "split", "layer"]
    pvals = {}
    for k, g in atlas_df.groupby(key, dropna=False):
        gap = (g["score"].astype(float) - g["random_init_score"].astype(float)).to_numpy()
        gap = gap[np.isfinite(gap)]
        if gap.size == 0:
            pvals[k] = 1.0
            continue
        est, _, _, se = _seed_bootstrap(list(gap), seed=boot_seed, B=B)
        p = _one_sided_p(est, se)
        pvals[k] = p if np.isfinite(p) else 1.0  # unresolved p -> conservative (never significant)
    ordered_keys = list(pvals.keys())
    q = correct([pvals[k] for k in ordered_keys], method="bh") if ordered_keys else []
    qmap = {k: float(q[i]) for i, k in enumerate(ordered_keys)}
    tuples = list(map(tuple, atlas_df[key].itertuples(index=False, name=None)))
    atlas_df["p_decode"] = [pvals.get(t, 1.0) for t in tuples]
    atlas_df["q_bh"] = [qmap.get(t, 1.0) for t in tuples]
    return atlas_df


def _read_y(meta, target) -> np.ndarray:
    """Read a target's label column(s) from meta (phi_psi -> [phi,psi]; model-score -> its
    provenance column; else the target's own name)."""
    name = getattr(target, "name", str(target))
    if name == "phi_psi":
        cols = ["phi", "psi"]
    elif getattr(target, "family", "real") == "model_score":
        cols = [_score_column(target)]
    else:
        cols = [name]
    arrs = [pd.to_numeric(meta[c], errors="coerce").to_numpy(dtype=float) for c in cols]
    return arrs[0] if len(arrs) == 1 else np.stack(arrs, axis=1)


def _probe_for(iso):
    from epistemic_geometry.probes import CircularProbe, ConfidenceProbe, RidgeProbe
    if iso in ("circle", "torus"):
        return CircularProbe(isometry=iso)
    if iso == "monotone":
        return ConfidenceProbe()
    return RidgeProbe()


def _finite_mask(y: np.ndarray) -> np.ndarray:
    return np.isfinite(y).all(axis=tuple(range(1, y.ndim))) if y.ndim > 1 else np.isfinite(y)


def _paired_delta_ell_bootstrap(view, truth, score, layers, L, seed, boot_seed, B, cluster_field):
    """Point Delta-ell + a residue-CLUSTER-bootstrap CI/se for one (truth, score) pair.

    Fits both probes ONCE per layer on TRAIN (train-only), then recomputes Delta-ell on bootstrap
    resamples of the TEST CLUSTERS using the fixed fitted probes' ``.score`` on the resampled test
    subset -- the honest sampling-uncertainty bootstrap the interface calls for (blocks = clusters,
    not rows, not seeds). Returns ``(point, lo, hi, se, n_test)`` or None if the cell is too thin.
    """
    _, mtr = view.read_single(layers[0], split_tag="train")
    _, mte = view.read_single(layers[0], split_tag="test")
    ytr_t, yte_t = _read_y(mtr, truth), _read_y(mte, truth)
    ytr_s, yte_s = _read_y(mtr, score), _read_y(mte, score)
    tr_ok = _finite_mask(ytr_t) & _finite_mask(ytr_s)
    te_ok = _finite_mask(yte_t) & _finite_mask(yte_s)
    if tr_ok.sum() < 8 or te_ok.sum() < 4:
        return None
    clusters = (mte[cluster_field].astype(str).to_numpy()[te_ok]
                if cluster_field in mte.columns
                else np.arange(int(te_ok.sum())).astype(str))
    yt, ys = ytr_t[tr_ok], ytr_s[tr_ok]
    yte_t2, yte_s2 = yte_t[te_ok], yte_s[te_ok]

    tp, sp, Xt, Xs = {}, {}, {}, {}
    for l in layers:
        Xtr, _ = view.read_single(l, split_tag="train")
        Xte, _ = view.read_single(l, split_tag="test")
        tp[l] = _probe_for(getattr(truth, "isometry", "none")).fit(Xtr[tr_ok], yt, seed=seed)
        sp[l] = _probe_for(getattr(score, "isometry", "none")).fit(Xtr[tr_ok], ys, seed=seed)
        Xt[l], Xs[l] = Xte[te_ok], Xte[te_ok]

    def _dl(idx):
        tcurve = {l: float(tp[l].score(Xt[l][idx], yte_t2[idx])) for l in layers}
        scurve = {l: float(sp[l].score(Xs[l][idx], yte_s2[idx])) for l in layers}
        return _delta_ell(tcurve, scurve, L)

    n_te = int(te_ok.sum())
    n_clusters = int(np.unique(clusters).size)   # unique non-redundant TEST clusters for this cell
    point = _dl(np.arange(n_te))
    ci = cluster_bootstrap(_dl, clusters, seed=boot_seed, B=int(B))
    return point, ci.lo, ci.hi, ci.se, n_te, n_clusters


def _derive_delta_ell(readers, targets, curves, cats, split, fit_seed, boot_seed, B,
                      underpowered_min, layers_cfg, nulls, min_clusters=0) -> pd.DataFrame:
    """Build the Delta-ell table. For each (truth real target, NON-SELF model_score target) on the
    same model x category x split: the POINT estimate and a residue-CLUSTER-bootstrap CI/p from
    fixed fitted probes re-scored on resampled clusters (``_paired_delta_ell_bootstrap``), the
    per-seed sign stability and grey flag from the atlas curves, then Holm correction across the
    reportable (non-greyed, powered) family.
    """
    by_key = {_tkey(t): t for t in targets}
    truth_keys = [k for k, t in by_key.items() if getattr(t, "family", "real") == "real"]
    score_keys = [k for k, t in by_key.items() if getattr(t, "family", "real") == "model_score"]

    rows: list[dict] = []
    for model_name, reader in readers.items():
        model_layers = layers_cfg if layers_cfg is not None else list(reader.layers())
        all_layers = list(reader.layers())
        L = (max(all_layers) + 1) if all_layers else 0
        for cat_name, cat_col, cat_val in cats:
            if cat_col is not None and cat_col not in reader.meta().columns:
                continue
            view = _CategoryView(reader, cat_col, cat_val)
            for tk in truth_keys:
                tc = curves.get((model_name, tk, cat_name))
                if not tc:
                    continue
                tn = getattr(by_key[tk], "name", tk)
                for sk in score_keys:
                    if getattr(by_key[sk], "producing_model", None) == model_name:
                        continue  # circular self-score: localizer only, never a reported Delta-ell
                    scv = curves.get((model_name, sk, cat_name))
                    if not scv:
                        continue
                    sn = getattr(by_key[sk], "name", sk)

                    # per-seed grey / n / sign stability from the atlas curves
                    greyed_any = any(tc[s]["greyed"] or scv[s]["greyed"] for s in tc if s in scv)
                    n_min = min([min(tc[s]["n_test_min"], scv[s]["n_test_min"])
                                 for s in tc if s in scv] or [0])
                    per_seed = [_delta_ell(tc[s]["by_layer"], scv[s]["by_layer"], tc[s]["L"])
                                for s in tc if s in scv]
                    signs = {int(np.sign(d)) for d in per_seed if d != 0}
                    sign_stable = len(signs) <= 1

                    boot = None
                    try:
                        boot = _paired_delta_ell_bootstrap(
                            view, by_key[tk], by_key[sk], model_layers, L, fit_seed,
                            boot_seed, B, "cluster_id")
                    except Exception:
                        boot = None
                    if boot is None:
                        # No joint (truth AND score) co-finite TEST support -> the Delta-ell CI is
                        # undefined. Keep the per-seed point estimate for DISPLAY only and force the
                        # cell underpowered so it can never enter the confirmatory family or print
                        # as significant. (Silent killer: boot-None previously yielded p=0,
                        # significant=True with a NaN CI.)
                        est = float(np.mean(per_seed)) if per_seed else float("nan")
                        lo = hi = se = float("nan")
                        n_te = 0
                        n_clusters = 0
                        boot_ok = False
                    else:
                        est, lo, hi, se, n_te, n_clusters = boot
                        boot_ok = True
                    # CI-excludes-zero is the significance primitive. The Wald p is kept for ordering
                    # only and floored at 1/(B+1) so a collapsed bootstrap SE cannot manufacture a
                    # p ~ 1e-200 / q = 0.
                    ci_excludes_zero = bool(boot_ok and np.isfinite(lo) and np.isfinite(hi)
                                            and (lo > 0.0 or hi < 0.0))
                    p_raw = _two_sided_p(est, se)
                    p = (float("nan") if not np.isfinite(p_raw)
                         else float(max(p_raw, 1.0 / (float(B) + 1.0))))
                    # 'underpowered' = legitimately untestable (greyed / no bootstrap / thin joint
                    # N / too few non-redundant CLUSTERS). The cluster gate (M3) is the honest
                    # power unit -- residues within a chain are correlated, so N residues from k
                    # clusters has only k independent units; the pre-registered real-data threshold
                    # is ~100-150 clusters (set per config), 0 disables it (synthetic smoke). sign-
                    # instability across seeds is NOT a power filter (dropping sign-flipping cells
                    # before Holm inflates survivors); sign_stable is a reported flag only.
                    underpowered = bool(greyed_any or (not boot_ok) or (n_te < underpowered_min)
                                        or (min_clusters > 0 and n_clusters < min_clusters))
                    rows.append({
                        "truth": tn, "score": sn, "truth_key": tk, "score_key": sk,
                        "model": model_name, "category": cat_name, "split": split,
                        "delta_ell": est, "ci_lo": lo, "ci_hi": hi, "se": se,
                        "sign": int(np.sign(est)) if np.isfinite(est) else 0,
                        "delta_ell_per_seed": per_seed, "p_value": p,
                        "ci_excludes_zero": ci_excludes_zero,
                        "greyed": greyed_any, "sign_stable": sign_stable,
                        "n_test": n_te, "n_test_min": int(n_min), "n_clusters": int(n_clusters),
                        "underpowered": underpowered,
                    })

    df = pd.DataFrame(rows)
    if df.empty:
        df["q_holm"] = []
        df["significant"] = []
        return df
    # Holm over the confirmatory family = powered cells with a RESOLVED p (not greyed/underpowered,
    # not NaN-p). Significance ALSO requires the bootstrap CI to exclude zero, so a floored or
    # degenerate p can never carry significance on its own.
    reportable = (~df["underpowered"].to_numpy()) & np.isfinite(df["p_value"].to_numpy())
    q = np.full(len(df), np.nan)
    if reportable.any():
        q_sub = correct(df.loc[reportable, "p_value"].to_numpy(), method="holm")
        q[np.nonzero(reportable)[0]] = q_sub
    df["q_holm"] = q
    df["significant"] = ((df["q_holm"] < 0.05)
                         & reportable
                         & df["ci_excludes_zero"].to_numpy())
    return df
