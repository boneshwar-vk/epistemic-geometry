# RUN.md — end-to-end runbook (Plan-1)

How to drive the pipeline from a frozen split to the headline Δℓ, what each gate decides, and the
boundary facts to confirm the moment weights land. Everything up to real caching is **weight-free**
(numpy + pandas + pyarrow, CPU); only `eg-cache <real model>` and the gated interventions need GPU.

Each verb runs through the reproducibility harness (`cli/_runner.py`): it fixes seeds `[0..4]`,
**hash-verifies the split before any fit**, runs the M-H1 lints, and writes
`results/<phase>/<quantity>/<split>/<run_id>/{run_meta.json, REPORT.md}` (code SHA, config, split
hash, seeds, package versions). Configs live in `configs/` (YAML; JSON also accepted).

Install: `pip install -e .` (weight-free core) or `pip install -e '.[full]'` (adds torch, model
deps, matplotlib). Figures auto-fall back to a text/ASCII rendering when matplotlib is absent.

---

## 0. Standing gate (run anytime, no weights)

```
eg-smoke                 # == python experiments/ext_smoke/run_ext_smoke.py ; == pytest tests/test_ext_smoke.py
python -m pytest tests/ -q
```

`eg-smoke` is the CI integration gate. It builds two synthetic caches with **different layer
counts** through the real `CacheWriter` + `rows_from_run`, freezes a hashed split, and asserts the
whole chain: circularity guard, `align` coverage, **Δℓ recovered in fractional depth with the
planted sign** (truth shallower than confidence ⇒ Δℓ<0, cross-model), size/MSA as a regressed
covariate with a size-facet negative control, underpowered flagging, the forest reduction renders,
and the Phase-0 / MPU-0 numbers reproduce. **If `eg-smoke` is red, stop** — the plumbing is broken,
not the science.

---

## 1. The verb sequence once weights land

```
# (a) FREEZE the split first — a committed, hashed artifact, before any fit (contract #4).
eg-freeze-splits -c configs/freeze_splits_dihedrals.yaml
#     -> results/splits/<quantity>/<split>/<run_id>/split_manifest.json   (record its content_sha256)

# (b) CACHE activations. ESM3 (seq-only, structure track OFF; BOTH confidence signals: pLDDT AND
#     structure-token predictive entropy, M6) and Boltz-2 (single + interface-subset pair).
#     Set split_path in the config to the frozen manifest from (a); the writer records its hash.
eg-cache -c configs/cache_esm3_dihedrals.yaml       # GATED until ESM3-open weights + torch present
eg-cache -c configs/cache_boltz2_<quantity>.yaml    # Track-B (pair); write your config from the esm3 one
#     INGEST score-only models (AF3 / Protenix): parse their confidence JSON + predicted mmCIF into
#     provenance-stamped score columns (score__af3__*, score__protenix__*) joined via rows_from_run.
#     These models expose NO activations (is_activation_probed=False) — scores only.

# (c) LOCALIZATION ATLAS — the per-layer "which layers encode X" map (Phase-1 headline).
eg-probe-atlas -c configs/probe_atlas_dihedrals.yaml

# (d) TRUTH-vs-CONFIDENCE — Δℓ(truth, confidence) in fractional depth. The model's OWN score is
#     self_score_trivial (circular; localizer only). The REPORTED Δℓ uses a NON-self confidence:
#     the cross-model leg (decode AF3/Protenix/Boltz confidence from ESM3 activations).
eg-truthconf -c configs/truthconf_dihedrals.yaml

# (e) DICTIONARIES — matched-BITS (never matched-width) control: scalar TopK SAE vs Euclidean block
#     vs the fixed curved block, at one layer, judged by identifiability at equal description length.
eg-dict -c configs/dict_dihedrals.yaml

# (f) The full SWEEP + tidy tables + figures across (model × target × category × split × seed).
eg-sweep -c configs/sweep_dihedrals.yaml
eg-atlas-table --sweep-dir results/<phase>/<quantity>/<split>/<run_id>   # re-emit tables/figures

# (g) GATED causal experiments (GPU; only after the probe GO gates pass — see §2).
eg-persistence -c configs/persistence.yaml          # does a mid-layer edit survive to the output?
eg-wraparound  -c configs/wraparound.yaml           # steer a full 2π, check return-to-baseline
```

Legality is enforced automatically and illegal cells are **skipped and logged** (`skipped.parquet`),
never silently run: a pair target on a model with no pair rep (`pair_target_no_pair_rep`), any
activation cell on a score-only model (`score_only_no_activations`), a cross-model score absent from
a cache (`score_column_absent`), and a model's own score decoded from its own activations
(`self_score_trivial` — localizer only, never a reported Δℓ).

---

## 2. Go / no-go gates (pre-registered; freeze thresholds before the first real run)

| Gate | What it checks | GO condition |
|---|---|---|
| **Plumbing** | `eg-smoke` + `pytest` | all green on CPU, no weights |
| **Split power** (freeze time) | confidently-wrong slice in the **test** split | ≥ ~45–55 cases (`cw_slice_counts.test_powered`); else Track-A is underpowered → Track-B or report the limitation |
| **Determinism** | re-cache reproduces; fp16-store vs fp32-math stable | identical MANIFEST sha256; metric stable across fp16/fp32 |
| **Join coverage** | `rows_from_run` 1:1 assert + `align` coverage | join 1:1; coverage reported; insertion/gap/ligand tests pass |
| **Identity** (per layer) | held-out circular/toroidal R² | beats **nuisance AND random-init by ≥ 0.15** (`ProbeResult.go`), curve not greyed |
| **Localization** | atlas prominence | a localized (non-flat, decodable) peak; low-prominence cells greyed, no headline depth |
| **Δℓ** (headline) | depth\*(truth) − depth\*(confidence), fractional depth | sign stable across seeds **and models**; Holm-significant on the Δℓ family; cell not underpowered/greyed |
| **Persistence** (G2) | mid-layer edit survives generation | survival ratio clears its threshold — **gates the entire steering budget** |
| **Wrap-around** | return-to-baseline at 2π (`metrics.wrap_closure`) | closure residual small; structure-derived phase-slip validates |

A clean **NO-GO with the plumbing gates green is itself the honest minimum-publishable result.**

---

## 3. §13 boundary facts — confirm when weights are added

Every real-model internal is **UNVERIFIED** and isolated in a single `# TODO(weights): confirm`
constant block at the top of each adapter, so nothing is buried in logic. Confirm each against the
real model/dataset **before it gates a result** (the weight-free core does not depend on any of
these; the synthetic adapter backs all CI).

**ESM3-open** (`models/esm3.py`): `d_model` (= 1536?), transformer block count (`n_layers` = 48?),
RoPE yes/no, the per-layer residual-stream hook path, **whether a per-residue pLDDT is emitted on
sequence-only input** (else use structure-token predictive entropy as the confidence `c`), the
structure-token logits attribute (for entropy), how to **disable the structure track** at inference
(else dihedral decode is trivial — an auto-reject), the leading BOS/CLS and trailing EOS token
counts to strip (`rows_from_run` strips special tokens — confirm the convention), the gated HF model
id and load/forward entrypoints, and structure-token → (φ,ψ) decode fidelity.

**Boltz-2** (`models/boltz2.py`): single width `d_single` (= 384?), **pair width `d_pair`** (= 128?,
Track-B sizing), trunk/Pairformer block count, the recycle count to pin + that the forward is
iterative (cache at the final recycle), the single/pair residual hook paths, the affinity field name
and units (log10 IC50?), and the exact confidence field names emitted.

**Score-only AF3 / Protenix** (`models/af3.py`, `models/protenix.py`, `models/_scoreonly.py`): the
confidence-JSON schema and field names, the predicted-mmCIF `_atom_site` conventions
(representative atom = CA?), and modified-residue detection from het-polymer rows. AF3 aliases to
Protenix / OpenFold3 where a runnable model is needed.

**Determinism / numerics**: re-cache reproduces the MANIFEST sha256; the 0.15 go-margin is stable
across fp16-store vs fp32-math.

**Datasets & licenses** (see `docs/datasets.md` "Verify before the paper"): CATH S40 domain count;
the exact **Tsuboyama** Zenodo version + ML-ready single-mutant count (WT-domain CATH split, never
per-mutant); PLINDER/PINDER/PDBBind/CASF/FireProtDB/Bernett counts + licenses; PINDER license; the
reusable-codebase LICENSE files.

**Auto-reject traps to re-check every run** (`docs/datasets.md`): structure track left ON; random /
legacy / per-mutation splits; DIPS→DB5 interface leak; specificity AUROC with no protein-dependence
control; pooled Ki/IC50/Kd; **target = the model's own predicted score** (PairSAE circularity — the
`self_score_trivial` guard); B-factors as the sole dynamics label; any number not reported as
`trained − random-init` and not beating the leakage probe.
