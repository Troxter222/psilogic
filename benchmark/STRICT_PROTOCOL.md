# Strict mechanism protocol

Run commands from the repository root. Strict mode is an opt-in research
protocol for NLP and ViT; the legacy benchmark remains available. Real-data
results from the new protocol have not yet been produced.

## Local verification

```bash
python -m pytest tests/test_research_protocol.py
python research/mechanism/run.py --output-dir research/mechanism/results/my_cpu_pilot
OMP_NUM_THREADS=1 python -m benchmark.fairbench \
  --strict --smoke-test --arenas nlp vit \
  --optimizers adamw psilogic_none psilogic_constant psilogic psilogic_delayed \
  --device cpu --no-amp --num-workers 0 --no-tensorboard --no-plots \
  --output-dir results/my_strict_smoke
```

Output directories must be new or empty in strict mode. Smoke tests explicitly
use synthetic data and a named tiny vision model; they are plumbing checks,
not TinyStories/CIFAR evidence. The CPU mechanism pilot is an exploratory
quadratic experiment, not a real-data benchmark.

## What strict mode enforces

- No architecture fallback: real-data ViT uses
  `timm:vit_tiny_patch16_224`, `pretrained=False`.
- CIFAR-100 official train is split, stratified by class, into 45,000 training
  and 5,000 tuning examples with split seed 1729. Official test is reserved.
  Split indices, image-array hashes and transform representations are saved.
- NLP requires complete explicit JSONL exports of the official train and
  validation datasets, one `{"text": "whole story"}` object per line, and a
  declared source revision. No truncation to a character budget or fallback
  to a synthetic corpus is allowed. Input hashes identify the supplied data;
  they do not authenticate that a supplied file is official TinyStories.
- Held-out stories are partitioned deterministically by shuffled sorted content
  hashes into two halves of distinct content groups. Duplicate copies stay
  together; actual story counts can differ. Train/held-out exact stripped-text
  duplicates are rejected. This is not a near-duplicate detector.
- Training windows sample starts throughout the full byte corpus. Evaluation
  uses fixed nonoverlapping windows, including all complete windows and
  dropping only the final tail. Parts are split by story before concatenation.
- Tuning seeds and evaluation seeds are disjoint. LR candidates are averaged
  across all tuning seeds; a candidate must succeed for all those seeds.
  Each method has its own LR search with the same configured trial budget.
- A multi-candidate LR winner on a grid boundary stops the run. Expand the
  grid equally before confirming. Explicit single-candidate grids and
  `fixed_lrs` are allowed, but are declarations of a fixed recipe, not tuning.
- Strict OOM handling records a failed run without changing its batch size.
  Failed runs remain in summaries and are excluded from quality aggregation;
  paired sample counts and completeness are explicit.
- Pilot configs use `evaluate_test=false`. Only a separately frozen
  confirmation config should unlock test. With `evaluate_test=true`, the
  final checkpoint is evaluated on test once per evaluation run. LR sweeps
  never evaluate test. There is no test-based checkpoint selection.
- Requested CUDA cannot silently become CPU, and model compilation fallback
  is disabled. Research controls and strict baselines use scalar execution.

## Research variants

| Name | Applied trust |
| --- | --- |
| `adamw` | Standard PyTorch AdamW; separate epsilon convention |
| `psilogic_none` | Production PsiLogic arithmetic, gamma=0, trust=1 |
| `psilogic_constant` | Same arithmetic, fixed trust=0.99 from the first step |
| `psilogic` in strict mode | Production detector and scalar moments, default gamma=0.05 and explicit warmup=500 |
| `psilogic_delayed` | Previous computed trust on this trajectory; first trust=1 |
| `psilogic_norm_only` | Norm component only, original 0.5 coefficient retained |
| `psilogic_disagree_only` | Disagreement component only, original 0.5 coefficient retained |
| `lion` | Local reference Lion, betas=(0.9,0.99), scalar execution |

All PsiLogic research variants disable AGC, centralization, secondary decay,
auto-gamma, Lion mode and internal gamma scheduling. External LR schedules
remain available. All use the same production epsilon convention and FP32
state. The constant control is equivalent to LR scaling when decay is zero;
its discrete LR grid need not have the same optimum as another grid.
Delayed trust is stored per tensor and checkpointed. It does not make Adam's
current second moment predictable. These variants are research code, not
new public presets or a validated speed optimization.

## Real-data pilots

Install benchmark dependencies, including `timm` and `scipy`, in the active
environment (`python -m pip install -e ".[benchmark]" timm scipy matplotlib`). The templates below describe substantial GPU workloads; neither
has been launched as part of this implementation.

```bash
python -m benchmark.fairbench --config benchmark/configs/strict_nlp_pilot.json
python -m benchmark.fairbench --config benchmark/configs/strict_vit_pilot.json
```

For NLP, place the complete JSONL files at the paths in the config and replace
`REPLACE_WITH_EXACT_DATASET_REVISION` with the actual exported revision.
The old `train_tokens.npy` / `val_tokens.npy` cache is insufficient because
it does not preserve story boundaries and provenance. Byte corpora are
streamed to memory-mapped caches; held-out story records are read in memory.
A full scan validates sources on each preparation. Do not run concurrent
preparations into the same data-root/cache.

The NLP pilot is an 8-layer, width-512, 8-head, context-512 byte GPT with
batch=64 and 2,000 updates. ViT uses 30 epochs, batch=128, with a 5-epoch LR
warmup. Both are zero-decay mechanism recipes. Check baseline learning and
memory first; choose a common feasible batch recipe before comparisons.
Gradient accumulation is not implemented by this harness yet.

The two templates use an Adam-family LR grid and a separate ten-times-smaller
Lion grid. CLI options override JSON only when explicitly provided. Use a
new config and output directory to change the protocol. These templates do
not implement the full three-task confirmation plan from the research note.

## Artifacts and interpretation

- `config.json`: requested protocol and hardware metadata.
- `provenance.json`, `source_snapshot.zip`: commit, dirty status, source
  hashes, source snapshot and relevant package versions. Untracked research
  source is included in the snapshot.
- `data_<arena>.json`: actual data/split metadata.
- `runs/*.json`: resolved optimizer groups, model class/repr/config, parameter
  shapes/dtypes, scalar backend, seeds, actual step counts, budgets and results.
  Construction/arena errors are also recorded in `failure.json` and raised.
- `lr_sweep.csv`: per-candidate/seed outcomes when selection completes;
  per-run JSON records remain available if selection stops at a grid boundary.
- `steps.csv`: training/validation curves plus actual soft signal, tensor-level
  trust quantiles and cap frequency. Inactive cancellation stays zero.
- `summary.csv`, `aggregate.csv`: all run outcomes and successful-run summaries.
- `comparison_families.json`, `significance.csv`: paired mean differences,
  Student-t uncertainty intervals, effect sizes, and Holm correction across
  tasks within each declared family. Primary: full detector vs AdamW and
  gamma=0; controls: constant/delayed; other comparisons are secondary.
  Intervals are unadjusted descriptive intervals, not simultaneous intervals.
  Three seeds do not support reliable equivalence or normality claims.

`wall_time_s` covers the training loop, diagnostics and tuning-validation
passes, including final tuning evaluation; it excludes construction, search
and final test evaluation. `test_time_s` is separate. Diagnostic overhead is
included rather than hidden. Each source-snapshot backend claim is about
scalar execution; this experiment cannot estimate fused production overhead.

An optional config `target` (or `--target`) records the first observed tuning
metric crossing at configured evaluations. Fix the threshold on tuning data
before confirmation. `target_reached=0` means the accompanying
`time_to_target_or_censor_s` is a censoring time. Do not average these values
as successful time-to-target measurements. The fixed-budget primary metric
is separate from this secondary analysis. The CPU pilot's results include
boundary flags and must remain exploratory until its LR searches are closed.
