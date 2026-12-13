"""cli.main -- argparse dispatch for the Plan-1 verbs (interfaces.md §9).

Verbs: ``eg-freeze-splits, eg-cache, eg-probe-atlas, eg-truthconf, eg-dict, eg-sweep,
eg-atlas-table, eg-persistence, eg-wraparound, eg-smoke``. Each opens a
:class:`~epistemic_geometry.cli._runner.RunContext` (seeds [0..4], split hash-verify, M-H1 lints,
``results/<phase>/<quantity>/<split>/<run_id>/`` with ``run_meta.json`` + ``REPORT.md``) and then
calls the library -- the CLI holds no science of its own.

Weight-free verbs (``eg-smoke``, a synthetic ``eg-cache``/``eg-sweep``) run on CPU with numpy
alone. Verbs that need model weights (a real ``eg-cache``) or GPU interventions
(``eg-persistence``/``eg-wraparound``) emit an actionable GATED report rather than crashing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from ._runner import RunContext, load_config

__all__ = ["main", "freeze_splits", "cache", "probe_atlas", "truthconf", "dict_cmd", "sweep",
           "atlas_table", "persistence", "wraparound", "smoke"]

_VERBS = ("freeze-splits", "cache", "probe-atlas", "truthconf", "dict", "sweep", "atlas-table",
          "persistence", "wraparound", "smoke")


# --------------------------------------------------------------------------- #
# shared config -> objects helpers
# --------------------------------------------------------------------------- #
def _readers_from_config(cfg: dict) -> dict:
    """Open ``{model: CacheReader}`` from a config's ``caches`` block.

    Accepts either ``caches: {root: <dir>, models: [a, b]}`` or
    ``caches: [{model: a, root: <dir>}, ...]``.
    """
    from epistemic_geometry.data.cache import CacheReader
    caches = cfg.get("caches")
    readers = {}
    if isinstance(caches, dict):
        root = caches["root"]
        for m in caches.get("models", []):
            readers[m] = CacheReader(root, m)
    elif isinstance(caches, list):
        for c in caches:
            readers[c["model"]] = CacheReader(c.get("root", cfg.get("cache_root")), c["model"])
    else:
        raise ValueError("config needs a 'caches' block (dict with root+models, or a list).")
    return readers


def _targets_from_config(cfg: dict) -> list:
    """Build TargetSpecs from a config's ``targets``: registry names, or inline dict specs."""
    from epistemic_geometry.data.targets import REGISTRY, TargetSpec
    out = []
    for t in cfg.get("targets", []):
        if isinstance(t, str):
            if t not in REGISTRY:
                raise ValueError(f"unknown target {t!r}; known: {sorted(REGISTRY)}")
            out.append(REGISTRY[t])
        elif isinstance(t, dict):
            out.append(TargetSpec(**t))
        else:
            raise ValueError(f"bad target entry {t!r}")
    return out


def _categories_from_config(cfg: dict):
    return cfg.get("categories")


# --------------------------------------------------------------------------- #
# verbs
# --------------------------------------------------------------------------- #
def cmd_freeze_splits(args) -> int:
    from epistemic_geometry.data.splits import SplitSpec, freeze_split
    cfg = load_config(args.config)
    spec_d = cfg.get("spec") or {}
    spec = SplitSpec(**spec_d)
    items = cfg.get("items")
    if items is None and cfg.get("items_json"):
        with open(cfg["items_json"]) as f:
            items = json.load(f)
    if not items:
        raise ValueError("eg-freeze-splits: config needs 'items' (inline) or 'items_json' (path).")
    ctx = RunContext.open("splits", cfg.get("quantity", spec.name), spec.name, cfg,
                          results_root=args.results_root)
    manifest = freeze_split(spec, items)
    out = cfg.get("out") or ctx.path("split_manifest.json")
    manifest.write(out)
    ctx.add_meta(split_hash=manifest.content_sha256, split_manifest_path=out,
                 counts=manifest.counts, cw_slice_counts=manifest.cw_slice_counts)
    cw = manifest.cw_slice_counts
    body = (
        f"Froze split **{spec.name}** ({spec.method}).\n\n"
        f"- manifest: `{out}`\n- content_sha256: `{manifest.content_sha256}`\n"
        f"- counts: `{json.dumps(manifest.counts)}`\n"
        f"- confidently-wrong power: test={cw['by_split'].get('test')} "
        f"(min needed {cw['min_needed']}; test_powered={cw['test_powered']})\n\n"
        f"> {cw['note']}\n"
    )
    paths = ctx.finish(body, title=f"freeze-splits: {spec.name}")
    print(f"[eg-freeze-splits] wrote {out}\n  hash={manifest.content_sha256}\n  {paths['report']}")
    return 0


def cmd_cache(args) -> int:
    """Build an activation cache. Synthetic models run weight-free; real models need torch."""
    from epistemic_geometry.data.cache import CacheWriter, CacheReader, rows_from_run
    cfg = load_config(args.config)
    mcfg = cfg.get("model") or {}
    model_kind = mcfg.get("kind", "synthetic")
    split_hash = cfg.get("split_hash", "unfrozen")
    root = cfg["cache_root"]
    ctx = RunContext.open("cache", cfg.get("quantity", "activations"),
                          cfg.get("split", "synthsplit"), cfg, results_root=args.results_root,
                          split_path=cfg.get("split_path"))
    if ctx.split_hash:
        split_hash = ctx.split_hash

    if model_kind != "synthetic":
        # real adapters import torch lazily; without weights this is a GATED path.
        body = (
            f"GATED: caching model `{model_kind}` needs its weights + torch, which are not "
            "installed in the weight-free core. Install the `full` extra and the model weights, "
            "then re-run. See RUN.md.\n"
        )
        ctx.add_meta(gated=True)
        ctx.finish(body, title=f"cache (GATED): {model_kind}")
        print(f"[eg-cache] GATED for model {model_kind}: see {ctx.path('REPORT.md')}")
        return 0

    from epistemic_geometry.models.synthetic import SyntheticAdapter
    ad = SyntheticAdapter(
        n_layers=mcfg.get("n_layers", 8), d_single=mcfg.get("d_single", 16),
        truth_layer=mcfg["truth_layer"], score_layer=mcfg["score_layer"],
        d_pair=mcfg.get("d_pair"), seed=mcfg.get("seed", 0),
        noise=mcfg.get("noise", 0.4), name=mcfg.get("name", "synthetic"),
    )
    import numpy as np
    n_tokens = cfg.get("n_tokens", 400)
    out = ad.run({"n_tokens": n_tokens})
    c = np.asarray(out.scores["synth_score"])
    out.scores = {"plddt": c}  # the model's OWN confidence -> self_score_trivial on this model
    gt = {"phi": out.truth["theta1"], "psi": out.truth["theta2"],
          "helix_phase": out.truth["theta1"],
          "rel_sasa": 0.5 + 0.3 * np.sin(out.truth["theta1"])}  # non-periodic control
    single, pair, meta = rows_from_run(out, ground_truth=gt)
    # add split/cluster/covariate/facet columns deterministically
    rng = np.random.default_rng(mcfg.get("seed", 0) + 101)
    ncl = max(1, cfg.get("n_clusters", 8))
    cl_neff = {k: float(rng.uniform(5.0, 500.0)) for k in range(ncl)}
    neff_med = sorted(cl_neff.values())[ncl // 2]
    for i, r in enumerate(meta):
        clk = i % ncl
        r["split_tag"] = "train" if (i % 5) < 3 else "test"
        r["cluster_id"] = f"c{clk}"
        r["n_eff"] = cl_neff[clk]
        r["length"] = float(n_tokens)
        r["category_size"] = "large" if cl_neff[clk] >= neff_med else "small"
        r["score__scorer__conf"] = float(c[i])  # external scorer confidence (non-self Delta-ell)
    w = CacheWriter(root, ad.name, d_single=ad.d_single, d_pair=ad.d_pair, layers=ad.layers())
    w.add_chain("A", None, single, pair, meta)
    manifest = w.finalize(split_hash, ctx.code_sha)
    rd = CacheReader(root, ad.name)
    rd.verify_integrity()
    ctx.add_meta(cache_manifest=manifest, n_rows=manifest["n_rows"])
    body = (f"Built synthetic cache `{ad.name}` ({manifest['n_rows']} rows, "
            f"{len(ad.layers())} layers) at `{os.path.join(root, ad.name)}`; integrity verified.\n")
    ctx.finish(body, title=f"cache: {ad.name}")
    print(f"[eg-cache] wrote cache {ad.name} ({manifest['n_rows']} rows); {ctx.path('REPORT.md')}")
    return 0


def cmd_sweep(args) -> int:
    from epistemic_geometry.sweep import run_sweep
    from epistemic_geometry import viz
    cfg = load_config(args.config)
    readers = _readers_from_config(cfg)
    targets = _targets_from_config(cfg)
    ctx = RunContext.open(cfg.get("phase", "phaseX"), cfg.get("quantity", "sweep"),
                          cfg.get("split", "synthsplit"), cfg, results_root=args.results_root,
                          split_path=cfg.get("split_path"))
    ctx.bind_caches(readers)  # M1: hard-stop unless every cache was built under the frozen split
    res = run_sweep(readers, targets, categories=_categories_from_config(cfg),
                    split=cfg.get("split", "synthsplit"), seeds=ctx.seeds,
                    nulls=cfg.get("nulls", 20), bootstrap=cfg.get("bootstrap", 200),
                    underpowered_min=cfg.get("underpowered_min", 40),
                    min_clusters=cfg.get("min_clusters", 0),
                    out_dir=ctx.run_dir)
    forest = viz.forest_plot(res.delta_ell)
    hm = viz.heatmap(res.atlas)
    forest.save(ctx.path("forest"))
    hm.save(ctx.path("heatmap"))
    body = _sweep_report(res, forest, hm)
    ctx.add_meta(n_delta_ell=len(res.delta_ell), n_atlas_rows=len(res.atlas),
                 n_skipped=len(res.skipped))
    ctx.finish(body, title=f"sweep: {cfg.get('quantity', 'sweep')}")
    print(f"[eg-sweep] {len(res.delta_ell)} Delta-ell cells, {len(res.atlas)} atlas rows; "
          f"{ctx.run_dir}")
    return 0


def _sweep_report(res, forest, hm) -> str:
    lines = [
        "## Delta-ell (truth vs model confidence)\n",
        "> **Scope (within-architecture).** Each Delta-ell is depth*(truth) - depth*(score) with "
        "BOTH legs decoded from the SAME model's layers, where depth* is the commitment/saturation-"
        "onset depth. Fractional depth is commensurable only WITHIN one stack, so rows are reported "
        "PER MODEL and cross-model agreement is read as SIGN CONSISTENCY, never a subtraction across "
        "architectures. The `score` leg is an EXTERNAL/borrowed confidence signal (a model's OWN "
        "score is a localizer only -- `self_score_trivial` -- and never a reported Delta-ell).\n",
    ]
    if res.delta_ell.empty:
        lines.append("_no Delta-ell cells produced_\n")
    else:
        cols = ["truth", "score", "model", "category", "delta_ell", "ci_lo", "ci_hi",
                "ci_excludes_zero", "sign", "q_holm", "significant", "n_clusters", "underpowered"]
        cols = [c for c in cols if c in res.delta_ell.columns]
        lines.append(res.delta_ell[cols].to_string(index=False))
        lines.append("")
    lines.append("\n## Forest plot (text)\n\n```\n" + forest.text + "\n```\n")
    lines.append("\n## Localization heatmap (text)\n\n```\n" + hm.text + "\n```\n")
    if not res.skipped.empty:
        lines.append("\n## Skipped (illegal) cells\n\n```\n" +
                     res.skipped.to_string(index=False) + "\n```\n")
    return "\n".join(lines)


def cmd_probe_atlas(args) -> int:
    from epistemic_geometry.sweep import run_sweep
    cfg = load_config(args.config)
    readers = _readers_from_config(cfg)
    targets = _targets_from_config(cfg)
    ctx = RunContext.open(cfg.get("phase", "phase1"), cfg.get("quantity", "atlas"),
                          cfg.get("split", "synthsplit"), cfg, results_root=args.results_root,
                          split_path=cfg.get("split_path"))
    ctx.bind_caches(readers)  # M1: hard-stop unless every cache was built under the frozen split
    res = run_sweep(readers, targets, categories=_categories_from_config(cfg),
                    split=cfg.get("split", "synthsplit"), seeds=ctx.seeds,
                    nulls=cfg.get("nulls", 20), bootstrap=cfg.get("bootstrap", 200),
                    underpowered_min=cfg.get("underpowered_min", 40),
                    min_clusters=cfg.get("min_clusters", 0),
                    out_dir=ctx.run_dir)
    from epistemic_geometry import viz
    hm = viz.heatmap(res.atlas)
    hm.save(ctx.path("heatmap"))
    body = ("## Per-layer localization atlas\n\n```\n" + hm.text + "\n```\n")
    ctx.finish(body, title="probe-atlas")
    print(f"[eg-probe-atlas] {len(res.atlas)} atlas rows; {ctx.run_dir}")
    return 0


def _truthconf_c3_report(res) -> str:
    """Markdown body for the C3 assembler leg: GO verdict + held-out geometry + de-tilted money."""
    rp = res.res_paired
    def _f(x):
        return "nan" if not (isinstance(x, (int, float)) and x == x) else f"{x:+.4f}"
    return (
        "## Truth-vs-confidence assembler (C3) -- GO verdict\n\n"
        f"**{res.go_reason}**\n\n"
        "### Geometry (held-out out-of-plane confidence structure)\n\n"
        "The confidence direction's component ORTHOGONAL to the truth plane is frozen from TRAIN and "
        "its predictivity is measured on HELD-OUT TEST, so a direction overfit to sampling noise "
        "cannot reproduce. Raw orthogonality is NOT used as evidence (random high-d subspaces are "
        "near-orthogonal); the descriptive principal angles are context only.\n\n"
        f"- out-of-plane partial correlation `rho_perp` = {res.rho_perp:+.4f}; bootstrap "
        f"CI=[{res.rho_perp_ci[0]:+.4f}, {res.rho_perp_ci[1]:+.4f}] (point lies inside its own CI)\n"
        f"- descriptive angles: ang_obs = {res.ang_obs:.4f} rad, ang_2h = {res.ang_2h:.4f} rad\n"
        f"- **GO_geometry = {res.go_geometry}** (requires rho_perp CI lower bound > 0)\n\n"
        "### Money (confidently-wrong ROC; paired DeLong, same cases)\n\n"
        f"- EXOGENEITY: label-vs-recovered-angle R^2 = {res.label_angle_r2:.3f} -> "
        f"exogenous_ok = {res.exogenous_ok} (a truth-derived label is REFUSED as circular)\n"
        f"- AUROC trust residual = {res.auroc_r:.4f} (DeLong CI lower bound = {_f(res.auroc_r_lo)}); "
        f"FAIRLY-ORIENTED confidence baseline = {res.auroc_c_fair:.4f} (orient={res.orient:+.0f})\n"
        f"- paired delta (r - fair c) = {_f(rp['delta'])}, CI=[{_f(rp['ci_lo'])}, {_f(rp['ci_hi'])}]\n"
        f"- confidently-wrong slice: n_cw = {res.n_cw} positives / {res.slice_n} slice "
        f"(m={rp['m']}, n={rp['n']})\n"
        f"- confidence-matched separation (synthetic diagnostic, NOT gated) = {res.matched_auroc:.4f}\n"
        f"- **GO_money = {res.go_money}** (exogenous AND powered AND AUROC_r CI_lo>min_auroc AND "
        "paired CI excludes 0; fails closed on non-exogenous / NaN / empty slice)\n\n"
        f"### Overall: **GO = {res.go}** (GO_geometry AND GO_money)\n"
    )


def cmd_truthconf(args) -> int:
    """The truth-vs-confidence leg.

    Two modes, chosen by the config:
      * C3 ASSEMBLER (preferred when the config declares ``confidence_col`` and ``atypical_col``
        plus a ``truth_col`` and ``layer``): read X at that layer from the cache and run
        `truthconf.assemble_truth_vs_confidence_from_cache`, reporting the GO verdict with the
        paired-DeLong numbers and the geometry (ang_obs vs ang_2h).
      * FALLBACK (otherwise, unchanged): the Delta-ell leg between a truth and a model-score target
        via ``run_sweep``.
    """
    from epistemic_geometry.sweep import run_sweep
    from epistemic_geometry import viz
    cfg = load_config(args.config)
    readers = _readers_from_config(cfg)
    targets = _targets_from_config(cfg)
    ctx = RunContext.open(cfg.get("phase", "phase2"), cfg.get("quantity", "truthconf"),
                          cfg.get("split", "synthsplit"), cfg, results_root=args.results_root,
                          split_path=cfg.get("split_path"))
    ctx.bind_caches(readers)  # M1: hard-stop unless every cache was built under the frozen split

    # --- C3 assembler branch: only when the config declares the C3 fields -------------------- #
    if cfg.get("confidence_col") and cfg.get("atypical_col") and cfg.get("truth_col") \
            and (cfg.get("layer") is not None):
        from epistemic_geometry.truthconf import assemble_truth_vs_confidence_from_cache
        model = cfg.get("model") or next(iter(readers))
        reader = readers[model]
        res = assemble_truth_vs_confidence_from_cache(
            reader, layer=int(cfg["layer"]), truth_col=cfg["truth_col"],
            confidence_col=cfg["confidence_col"], atypical_col=cfg["atypical_col"],
            split_train=cfg.get("split_train", "train"), split_test=cfg.get("split_test", "test"),
            cluster_col=cfg.get("cluster_col", "cluster_id"),
            hi_conf_quantile=cfg.get("hi_conf_quantile", 0.75),
            atypical_quantile=cfg.get("atypical_quantile", 0.75),
            n_boot=cfg.get("n_boot", 500), alpha=cfg.get("alpha", 0.05), seed=ctx.seeds[0],
            min_cw=cfg.get("min_cw", 10), min_auroc=cfg.get("min_auroc", 0.60),
            max_label_angle_r2=cfg.get("max_label_angle_r2", 0.5),
            n_harmonics=cfg.get("n_harmonics", 3))
        ctx.add_meta(c3_assembler=res.as_dict(), model=model, layer=int(cfg["layer"]))
        ctx.finish(_truthconf_c3_report(res), title="truthconf (C3 assembler)")
        print(f"[eg-truthconf] C3 assembler: GO={res.go} "
              f"(geometry={res.go_geometry}, money={res.go_money}); {ctx.run_dir}")
        return 0

    # --- fallback: the existing Delta-ell leg (unchanged) ------------------------------------ #
    res = run_sweep(readers, targets, categories=_categories_from_config(cfg),
                    split=cfg.get("split", "synthsplit"), seeds=ctx.seeds,
                    nulls=cfg.get("nulls", 20), bootstrap=cfg.get("bootstrap", 200),
                    underpowered_min=cfg.get("underpowered_min", 40),
                    min_clusters=cfg.get("min_clusters", 0),
                    out_dir=ctx.run_dir)
    forest = viz.forest_plot(res.delta_ell, title="Truth vs confidence (Delta-ell)")
    forest.save(ctx.path("forest"))
    body = _sweep_report(res, forest, viz.heatmap(res.atlas))
    ctx.finish(body, title="truthconf")
    print(f"[eg-truthconf] {len(res.delta_ell)} Delta-ell cells; {ctx.run_dir}")
    return 0


def cmd_dict(args) -> int:
    from epistemic_geometry.data.cache import CacheReader
    from epistemic_geometry.data.targets import REGISTRY
    from epistemic_geometry.dictionaries import (TopKSAE, EuclideanBlock, CircularBlock,
                                                 TorusBlock, matched_bits)
    cfg = load_config(args.config)
    ctx = RunContext.open(cfg.get("phase", "phase1"), cfg.get("quantity", "dict"),
                          cfg.get("split", "synthsplit"), cfg, results_root=args.results_root,
                          split_path=cfg.get("split_path"))
    rd = CacheReader(cfg["cache_root"], cfg["model"])
    ctx.bind_caches({cfg["model"]: rd})  # M1: hard-stop unless the cache was built under the split
    layer = cfg.get("layer", rd.layers()[len(rd.layers()) // 2])
    Xtr, _ = rd.read_single(layer, split_tag="train")
    Xte, _ = rd.read_single(layer, split_tag="test")
    target = REGISTRY[cfg["target"]] if cfg.get("target") in REGISTRY else None
    iso = getattr(target, "isometry", cfg.get("isometry", "none"))
    seed = ctx.seeds[0]
    width = cfg.get("width", 32)
    models = [TopKSAE(width=width, k=cfg.get("k", 4), seed=seed),
              EuclideanBlock(n_groups=cfg.get("n_groups", 8), b=cfg.get("b", 2),
                             l0=cfg.get("l0", 2), seed=seed)]
    if iso == "circle":
        models.append(CircularBlock(n_groups=cfg.get("circ_groups", 1), seed=seed))
    elif iso == "torus":
        models.append(TorusBlock(n_groups=cfg.get("torus_groups", 1), seed=seed))
    tbl = matched_bits(models, Xtr, Xte, target or _Duck(iso))
    rows = "\n".join(
        f"  {r['name']:>14}  bits={r['bits']:8.2f}  r2={r['r2']:+.3f}  "
        f"atoms={r['n_atoms']:.2f}  width={r['width']}" for r in tbl["rows"])
    body = (f"## matched-bits (layer {layer}, isometry {iso})\n\n```\n{rows}\n```\n\n"
            "Comparison axis is description-length (bits), never width: a curved block beats the "
            "scalar SAE only when it reconstructs as well at equal or fewer bits.\n")
    ctx.add_meta(matched_bits=tbl["rows"], layer=layer)
    ctx.finish(body, title="dict (matched-bits)")
    print(f"[eg-dict] matched-bits at layer {layer}; {ctx.run_dir}")
    return 0


class _Duck:
    def __init__(self, isometry):
        self.isometry = isometry
        self.level = "residue"


def cmd_atlas_table(args) -> int:
    """Re-emit the tidy atlas/Delta-ell tables + figures from an existing sweep output dir,
    or run a fresh sweep when given a sweep config."""
    cfg = load_config(args.config)
    import pandas as pd
    from epistemic_geometry import viz
    src = cfg.get("sweep_dir") or args.sweep_dir
    ctx = RunContext.open(cfg.get("phase", "phaseX"), cfg.get("quantity", "atlas_table"),
                          cfg.get("split", "synthsplit"), cfg, results_root=args.results_root)
    if src and os.path.exists(os.path.join(src, "atlas.parquet")):
        atlas = pd.read_parquet(os.path.join(src, "atlas.parquet"))
        delta = pd.read_parquet(os.path.join(src, "delta_ell.parquet"))
    else:
        from epistemic_geometry.sweep import run_sweep
        readers = _readers_from_config(cfg)
        targets = _targets_from_config(cfg)
        res = run_sweep(readers, targets, categories=_categories_from_config(cfg),
                        split=cfg.get("split", "synthsplit"), seeds=ctx.seeds,
                        nulls=cfg.get("nulls", 20), bootstrap=cfg.get("bootstrap", 200),
                        out_dir=ctx.run_dir)
        atlas, delta = res.atlas, res.delta_ell
    atlas.to_parquet(ctx.path("atlas.parquet"), index=False)
    delta.to_parquet(ctx.path("delta_ell.parquet"), index=False)
    forest = viz.forest_plot(delta)
    hm = viz.heatmap(atlas)
    forest.save(ctx.path("forest"))
    hm.save(ctx.path("heatmap"))
    body = _sweep_report(type("S", (), {"delta_ell": delta, "atlas": atlas,
                                        "skipped": pd.DataFrame()})(), forest, hm)
    ctx.finish(body, title="atlas-table")
    print(f"[eg-atlas-table] atlas={len(atlas)} rows, delta_ell={len(delta)}; {ctx.run_dir}")
    return 0


def _gated(args, verb: str, phase: str, note: str) -> int:
    cfg = load_config(args.config)
    ctx = RunContext.open(phase, cfg.get("quantity", verb), cfg.get("split", "gated"), cfg,
                          results_root=args.results_root)
    ctx.add_meta(gated=True)
    body = (f"GATED verb `{verb}`.\n\n{note}\n\n"
            "This is a causal / GPU experiment: it requires model weights, the `interventions` "
            "module, and the upstream probe GO gates to have passed. See RUN.md (go/no-go gates "
            "and the §13 boundary facts to confirm when weights land).\n")
    ctx.finish(body, title=f"{verb} (GATED)")
    print(f"[eg-{verb}] GATED: {ctx.path('REPORT.md')}")
    return 0


def cmd_persistence(args) -> int:
    return _gated(args, "persistence", "phase1",
                  "Persistence/commitment (does a mid-layer edit survive generation to output?) "
                  "needs an iterative forward and residual-stream writes -- weights + GPU.")


def cmd_wraparound(args) -> int:
    return _gated(args, "wraparound", "phase3",
                  "Wrap-around causal dose-response (steer the recovered coordinate a full 2*pi "
                  "and check return-to-baseline via metrics.wrap_closure) needs geodesic steering "
                  "in the live model -- weights + GPU.")


def cmd_smoke(args) -> int:
    """Run the weight-free extended smoke (the CI integration gate)."""
    import importlib.util
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    smoke_path = os.path.join(here, "experiments", "ext_smoke", "run_ext_smoke.py")
    spec = importlib.util.spec_from_file_location("eg_ext_smoke", smoke_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ok = mod.main()
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# argparse
# --------------------------------------------------------------------------- #
_DISPATCH = {
    "freeze-splits": cmd_freeze_splits, "cache": cmd_cache, "probe-atlas": cmd_probe_atlas,
    "truthconf": cmd_truthconf, "dict": cmd_dict, "sweep": cmd_sweep,
    "atlas-table": cmd_atlas_table, "persistence": cmd_persistence,
    "wraparound": cmd_wraparound, "smoke": cmd_smoke,
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eg", description="epistemic-geometry Plan-1 pipeline")
    sub = p.add_subparsers(dest="verb", required=True)
    for verb in _VERBS:
        sp = sub.add_parser(verb, help=f"eg-{verb}")
        sp.add_argument("-c", "--config", default=None, help="YAML/JSON config path")
        sp.add_argument("--results-root", default="results", help="results/ root directory")
        if verb == "atlas-table":
            sp.add_argument("--sweep-dir", default=None, help="existing sweep output dir")
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    return _DISPATCH[args.verb](args)


# -- console-script shims (one per verb; each injects its verb name) -- #
def _shim(verb):
    def run():
        sys.exit(main([verb] + sys.argv[1:]))
    return run


freeze_splits = _shim("freeze-splits")
cache = _shim("cache")
probe_atlas = _shim("probe-atlas")
truthconf = _shim("truthconf")
dict_cmd = _shim("dict")
sweep = _shim("sweep")
atlas_table = _shim("atlas-table")
persistence = _shim("persistence")
wraparound = _shim("wraparound")
smoke = _shim("smoke")


if __name__ == "__main__":
    sys.exit(main())
