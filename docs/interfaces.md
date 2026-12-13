# Interface contract (build against this)

Every module implements the APIs below so parallel work integrates cleanly. Rationale is in
`plan_1_complete.md` / `implementation.md`; this file is the **binding contract**. Python 3.13, numpy 2.x present;
**torch is NOT installed** — the weight-free core is pure numpy, and heavy deps (torch, esm, boltz, chai) are
imported **lazily inside real-adapter methods only**, never at module import. Everything except real-model
adapters must import and unit-test with numpy alone.

## Numeric & reproducibility conventions
- Activations stored **fp16**; **all math (projection, atan2, alignment, metrics) in fp32**. Helper
  ` egdtype`: `STORE = np.float16`, `MATH = np.float64`.
- Determinism: every fit takes `seed: int`; use `rng = np.random.default_rng(seed)`. No global RNG.
- **Unsupervised fits (PCA/SAE/BSF/ISA) fit on TRAIN rows only**, score on test. A fit that sees test rows is a bug.
- Fractional depth: a model's layer `l` of `L` maps to `frac = l / (L-1)` in `[0,1]`. All cross-model depth
  comparisons use `frac`, never raw `l`.

## 1. Activation cache (`data/cache.py`)
On-disk layout under `cache_root/<model>/`:
- `single/layer_<l>.f16.npy` — memmap `(N_rows, d_single)` for residue-level reps.
- `pair/layer_<l>.f16.npy` + `pair/index.parquet` — **interface-subset** pairs only (flat `(N_pairs, d_pair)` +
  columns `row_i,row_j`); never dense LxL.
- `meta.parquet` — one row per residue `global_row_index`, columns:
  `model, chain_id, auth_resi, insertion_code, token_index, cluster_id, split_tag, category_*`,
  ground-truth columns (`phi,psi,omega,helix_phase,rel_sasa,ss, …` nullable),
  model-score columns **provenance-stamped** `score__<producing_model>__<name>` (e.g. `score__boltz2__plddt`).
- `MANIFEST.json` — `{model, layers, d_single, d_pair, n_rows, split_hash, code_sha, created, sha256:{file:hash}}`.
APIs:
```
class CacheWriter:
    def __init__(self, cache_root, model, d_single, d_pair, layers): ...
    def add_chain(self, chain_id, token_map, single_acts: dict[int,np.ndarray],
                  pair_acts: dict[int,np.ndarray]|None, meta_rows: list[dict]): ...  # single_acts[l]=(n_res,d)
    def finalize(self, split_hash, code_sha): ...   # writes memmaps, meta.parquet, MANIFEST with sha256
class CacheReader:
    def __init__(self, cache_root, model): ...
    def layers(self) -> list[int]
    def read_single(self, layer, split_tag=None, rows=None) -> (acts fp32 (n,d), meta pd.DataFrame)
    def iter_pairs(self, layer, split_tag=None) -> (acts fp32, idx DataFrame)
    def meta(self) -> pd.DataFrame
    def align(self, other: "CacheReader") -> AlignResult   # residue intersection + coverage report (M-S8)
```
`AlignResult`: `.rows_a, .rows_b` (aligned index arrays), `.coverage: float`, `.dropped: dict` (ligand/modified/crop
counts). **align must report coverage; never silently drop.**

## 2. Splits & ground truth (`data/splits.py`, `data/ground_truth.py`)
```
@dataclass
class SplitSpec: name:str; method:str; params:dict; identity_threshold:float|None; time_cutoff:str|None
def freeze_split(spec, items) -> SplitManifest   # assigns train/val/test by cluster; hashes; writes JSON (committed)
#   methods: "mmseqs_time" (structure), "cath_domain" (Tsuboyama, never per-mutant),
#            "plinder","pinder","bernett" (complexes). Covariate/facet fields recorded, never used to split.
class SplitManifest: assignments:dict[str,str]; content_sha256:str; counts:dict; cw_slice_counts:dict  # M7 power
# ground truth: deterministic, from experimental structure/annotation — NOT from any model
def phi_psi(structure)->np.ndarray; def rel_sasa(structure)->np.ndarray; def secondary_structure(...)
def helix_phase(...); def contacts(...); # stubs now that raise NotImplementedError w/ docstring if dep missing
```

## 3. Model adapters (`models/base.py`, `models/<name>.py`)
```
@dataclass
class RepSpec: rep_kind:str  # "single"|"pair"
    layers:list[int]; forward_protocol:str  # "full_visible"|"iterative"|"diffusion"
@dataclass
class TokenMap: # maps model token index -> (chain_id, auth_resi, insertion_code, is_ligand, is_modified)
class ModelAdapter(ABC):
    name:str; n_layers:int; d_single:int; d_pair:int|None; is_activation_probed:bool
    def run(self, inputs) -> RunOutput                    # real adapters: lazy-import torch/esm/boltz here
    def extract_scores(self, out) -> dict[str,np.ndarray] # pLDDT/pTM/ipTM/PAE/affinity; provenance = self.name
    def token_map(self, out) -> TokenMap
    def hook_single(self, out, layers) -> dict[int,np.ndarray]   # activation-probed only
    def hook_pair(self, out, layers) -> dict[int,np.ndarray]|None
```
- Activation-probed: `esm3` (seq-only; cache BOTH pLDDT and structure-token entropy — M6), `boltz2`.
- **Score-only**: `af3`, `protenix` — implement `run/extract_scores/token_map`, raise on `hook_*`
  (`is_activation_probed=False`). AF3 aliases to protenix/openfold3 where a runnable model is needed.
- `models/synthetic.py`: `SyntheticAdapter(n_layers, d_single, truth_layer, score_layer, …)` — plants a truth
  signal at `truth_layer` and an independent "score" signal at a DIFFERENT `score_layer`; used for all CI.
- Real adapters’ internal facts (`d_model`, layer counts, score field names, hook points) are **UNVERIFIED** —
  put each behind a single constant block at the top of the file and mark `# TODO(weights): confirm`.

## 4. Targets registry (`data/targets.py`)
```
@dataclass
class TargetSpec: name:str; family:str  # "real"|"model_score"
    level:str  # "residue"|"pair"|"global"; isometry:str  # "none"|"circle"|"torus"|"monotone"
    producing_model:str|None; reduction:str  # how to go residue->global if needed
REGISTRY: dict[str,TargetSpec]   # phi_psi(torus), helix_phase(circle), rel_sasa(none,control), kd(monotone),
#   stability_dg(monotone), bsa(none), plddt/ptm/iptm/pae/ipsae/affinity(model_score, producing_model set)
```

## 5. Probes (`probes/`)  — supervised, train-only fit
```
@dataclass
class ProbeResult: score:float; score_ci:tuple; by_layer:dict[int,float]; isometry:str
class RidgeProbe / MLPProbe:      fit(X_tr,y_tr,seed); score(X_te,y_te)->float   # held-out R2 / accuracy
class CircularProbe:              # y is angle; uses metrics.circular_corr_up_to_isometry (fp32), train-fit align
class ConfidenceProbe:            # predicts a model_score c; same API
def localization_atlas(reader, target:TargetSpec, layers, nulls, seed) -> dict[int,ProbeResult]  # per-layer
```

## 6. Dictionaries (`dictionaries/`) — fit TRAIN only; later-PR controls
```
class TopKSAE(width,k,seed): fit(X_tr); encode(X)->codes; decode(codes)->X_hat; n_bits(X)->float
class EuclideanBlock(n_groups,b,l0,seed): ...            # BSF-style; group TopK
class CircularBlock(n_groups,seed) / TorusBlock(...):    # FIXED geometry (unit-circle code), mostly fitted
def matched_bits(models:list, X_tr, X_te, target)->table  # compare at equal description-length, never equal width
def isa_torus_factor(code4d, seed)->(theta1,theta2)       # G0b unsupervised torus factorization
```

## 7. Metrics additions (`metrics/`, extend existing fp32 core)
Already present: circular recovery/identity, circular_correlation, trust_residual, auroc. Add:
```
def toroidal_corr(true2, hat2)->float
def principal_angles(U_truth, U_conf)->np.ndarray ; with a matched-norm random null helper
def wrap_closure(outputs_over_2pi)->float           # return-to-baseline residual at 2*pi
def delong_ci(scores,labels)->(auroc,lo,hi)         # DeLong CI for the confidently-wrong slice
def betti(points, maxdim=2)->tuple                  # optional; cluster vs circle vs torus signature
def depth_star(by_layer:dict[int,float], L:int)->float   # fractional depth of the decodability peak (M1)
def delta_ell(truth_by_layer, score_by_layer, L)->float  # depth*(truth)-depth*(score) in fractional depth (M1)
```

## 8. Controls (`controls/`)
```
class NuisanceBaseline:  # decoder over {position/frac-depth, train-membership/cluster, model self-confidence,
                         # length, MSA-depth/N_eff}; every GO threshold = beat this + random-init by >=0.15
def random_init_adapter(adapter)->adapter            # same architecture, reinitialised weights
class LeakageProbe: ...                               # predicts split membership / cutoff era from the target
class ValidityFilter: ...                             # 3-leg: typicality, pLDDT/pTM, clash+ProteinMPNN refold (stub)
def cluster_bootstrap(fn, clusters, seed, B=1000)->ci
def correct(pvals, method="holm"|"bh")->qvals
def assert_no_score_as_split_or_covariate(config)    # M-H1 global lint: a model_score may never be split/covariate/nuisance
def assert_category_not_model_output(config)          # categories come from annotation, never a model output
```

## 9. Config, runner, CLI (`cli/` + `configs/`)
YAML config per (phase, quantity). Runner `_runner.py` sets seeds [0..4], **hash-verifies the split before any
fit**, runs the lint assertions (§8), writes `results/<phase>/<quantity>/<split>/<run_id>/{run_meta.json,REPORT.md}`.
Verbs: `eg-freeze-splits, eg-cache, eg-probe-atlas, eg-truthconf, eg-dict, eg-sweep, eg-atlas-table,
eg-persistence, eg-wraparound, eg-smoke`. `run_meta.json` records code_sha, config, split_hash, seeds, versions.

## 10. The weight-free extended smoke (`experiments/ext_smoke/`) — the CI gate
Two `SyntheticAdapter`s with DIFFERENT `n_layers`, each with truth at `truth_layer` and score at a different
`score_layer`, written through the real `CacheWriter`; then freeze-splits → atlas → dict → truthconf → Δℓ table.
Asserts: circularity guard labels self-decode trivial; `align` reports coverage; **Δℓ recovered in fractional
depth with the planted sign**; size/MSA enter as a regressed covariate (+ size-facet negative control); underpowered
strata flagged; forest-plot reduction renders; MPU-0 numbers reproduce. This must stay green on CPU with no weights.
```
