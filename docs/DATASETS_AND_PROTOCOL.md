# Datasets, metrics and comparison protocol

This document is the contract between a benchmark dataset and the evaluation pipeline. It
describes how to check what is runnable, how numbers are compared, and how to add a dataset.

## 1. Quick checks

```bash
# What is registered, and is it actually on disk?
python -m lamdiff.cli.run_experiment --list-datasets

# Run every dataset whose assets are present
python -m lamdiff.cli.run_experiment --datasets all-available --out-dir outputs/run_2026_12

# Run a specific dataset (fails fast with an actionable message if assets are missing)
python -m lamdiff.cli.run_experiment --datasets mtd2025_ts1 mtd2025_ts2
```

`--datasets` is the single switch that decides which arenas execute. An unavailable
dataset **never** degrades into a mock; it raises `DatasetUnavailableError` naming every
missing file and the command that produces it.

Registered datasets (`src/lamdiff/data/registry.py`):

| name | task kind | tasks | targets | metric profile | assets on disk |
|---|---|---|---|---|---|
| `mtd2025_ts1` | multi-target | 20 pairs | K=2 | `mtd_multi` | MTD2025 bundle + receptors |
| `mtd2025_ts2` | multi-target | 10 pairs | K=2 | `mtd_multi` | MTD2025 bundle + receptors |
| `mtd2025_jnk3_gsk3b` | multi-target | 1 | K=2 | `mtd_multi` | MTD2025 bundle + receptors |
| `mtd2025_oncology` | multi-target | 4 systems | K=2 and K=3 | `mtd_multi` | receptors |
| `mtd2025_selectivity` | selectivity | 2 | K=1 + anti-targets | `selectivity` | receptors |
| `crossdocked2020` | single-target | 100 proteins | K=1 | `sbdd_k1` | **needs `test_pairs.csv`** |
| `dualdiff_external` | multi-target | external | K=2 | `mtd_multi` | **needs task table** |

## 2. Statistic alignment (`lamdiff/evaluation/protocol.py`)

A docking score is only comparable to another score computed **the same way**. Each number
in a table answers one of these questions:

| statistic | meaning | typical source |
|---|---|---|
| `mean_all` | mean over the whole docked pool | "mean Vina over 10,000 molecules" |
| `median_all` | median over the pool | robust variant |
| `top_k_mean` (k) | mean of the best k molecules | "top-50 mean Vina" |
| `top_pct_mean` (p) | mean of the best p% | "top-10% by Vina" |
| `top1_best` | single best molecule | "best molecule for this pair" |

Our side always holds the full pool, so any statistic can be recomputed on demand:

```python
from lamdiff.evaluation.protocol import PoolScores, Statistic, compare

pool = PoolScores.from_metric_dict(metrics, targets=["P21917_WT", "P47870_WT"])
row = compare(pool, method="LaMGen", metric="max_vina",
              baseline_value=-8.90, baseline_statistic=Statistic.TOP1_BEST)
```

`compare` recomputes `TOP1_BEST` on **our** pool. It never compares our pool mean to their
best molecule. If the baseline's statistic is unknown the row is returned with
`comparable=False` (or raises with `strict=True`) rather than being rendered as a
comparison.

Mixing these produced a spurious ~4 kcal/mol "gap" in an earlier table: our 80-molecule
pool mean (−4.84) was printed next to LaMGen's single representative molecule (−8.90).
Matched statistics gave ≈2.5 kcal/mol, still uncalibrated across docking protocols.

### Selection protocol

Docking fewer molecules than were generated inflates top-k metrics. Every result records:

```json
"protocol": {
  "molecules_generated": 1000,
  "molecules_docked": 80,
  "selection": "first 80 of 1000 generated (selection protocol)"
}
```

Report this in the paper's caption; a top-50 metric computed from an 80-molecule docked
subset is not comparable to one computed from a 1000-molecule docked pool.

## 3. Baseline provenance (`configs/baselines/*.yaml`)

No number enters a table from a source file that does not carry provenance:

```yaml
- method: LaMGen
  dataset: mtd2025_ts1
  metric: top50_mean_vina
  metric_definition: VinaDock
  statistic: top_k_mean
  statistic_param: 50
  value: -8.63
  provenance: reported            # or: remeasured
  paper: "LaMGen, Nat. Commun. 2026, 10.1038/s41467-026-71737-w"
  table_ref: "Official Test Set 1 summary"
  protocol_note: "their receptor prep; not re-docked by us"
```

Validation at load time (`load_store`) rejects a record that is missing `paper`,
`table_ref` or `statistic` (for `reported`) or `run_id` / `docking_config` (for
`remeasured`), a null value without `unavailable_reason`, or a `top_k_mean` without `k`.
`VinaDock` and `VinaScore` are separate `metric_definition` values and must never be
merged into one column.

## 4. Adding a dataset

1. **Register** a `DatasetSpec` in `src/lamdiff/data/registry.py`:
   name, family, `TaskKind`, `MetricProfile`, number of tasks, `RequiredAsset` globs,
   per-task budgets, `baseline_dataset_key`, and the resolver module that prepares it.
2. **Resolve tasks**: write a resolver returning
   `lamdiff.evaluation.benchmarks.task.GenerationTask` objects (targets, molecule budget,
   anti-targets, reference actives). `crossdocked.py` is the worked example.
3. **Wire the arena** in `ARENA_BY_DATASET` (`cli/run_experiment.py`) if the dataset needs
   its own receptor wiring; otherwise it reuses `run_generation_task` unchanged.
4. **Add baseline records** to `configs/baselines/<dataset>.yaml`.
5. **Test**: task resolution, receptor registration, and one statistic alignment.

Nothing else changes: sampling, 2D/3D metrics, PoseBusters, docking and the aligned
comparison come from the shared path.

### CrossDocked2020 task table

The adapter accepts an explicit, auditable table rather than guessing a release layout:

```
data/crossdocked2020/test_pairs.csv
target_id,sequence,pdb_path,ligand_path,cx,cy,cz[,box,reference_smiles,pdb_id]
```

```bash
python -m lamdiff.data.prepare_crossdocked --list        # readiness, no heavy work
python -m lamdiff.data.prepare_crossdocked --with-embeddings
```

Receptors are symlinked into the docking receptor directory as `<PDB_ID>.pdb` and the
`target_id -> PDB id` mapping is injected into `OFFICIAL_RECEPTOR_PDB_MAP`, so the existing
Vina engine needs no modification. The box centre comes from the bound-ligand centroid,
the same ligand the table used.

## 5. Cache invalidation

Arena results are cached under `<out-dir>/arena_checkpoints/`. Each cache entry stores a
fingerprint of the code version, architecture, sampling budget, docking budget and seed.
Changing `--ts2-dock-per-pair` invalidates the entry instead of silently returning the
previous configuration's numbers. Use `--force-rerun` to bypass the cache entirely.

Every run also writes `<out-dir>/run_manifest.json` **before** training: argv, git
revision, code version, selected datasets with their availability, the loaded baseline
registry, and torch/CUDA/CPU facts.

## 6. What is deliberately refused

| Refused behaviour | Where |
|---|---|
| synthesising baseline molecules when a file is missing | `common.prepare_standardized_baseline_sdf` |
| hardcoded baseline latencies | same (latency must be attributable, else `NaN`) |
| silent surrogate docking | `ParallelDockingEvaluator(strict_real_docking=use_real_vina_python)` |
| synthetic DPO pairs (`torch.rand` rewards) | requires `LAMDIFF_ALLOW_SYNTHETIC_DPO=1` |
| toy "trained" model in benchmarks | requires `LAMDIFF_ALLOW_SYNTHETIC_BENCH=1` |
| mock training masquerading as real | `cli/train.py` refuses when a real bundle exists |

The two environment variables are set **only** by `tests/conftest.py`. Production runs
never set them.
