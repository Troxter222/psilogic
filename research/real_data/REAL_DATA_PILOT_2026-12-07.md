# Real-data pilot and NLP confirmation — 7 December 2026

**Result: negative.** On real data the chaos detector gives no measurable
benefit over tuned AdamW or over the same-arithmetic optimizer without the
detector. A favourable NLP direction seen in the 3-seed pilot did not
replicate on 10 new, pre-registered seeds. A constant trust of 0.99 beat the
real detector on every confirmation seed.

This closes ROADMAP milestones 4 (real-data pilot) and 5 (confirmation) for
the current detector. No acceleration or quality claim over AdamW is
supported.

## Setup

| | NLP | ViT |
| --- | --- | --- |
| Data | TinyStories, `roneneldan/TinyStories@f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` | CIFAR-100 (torchvision) |
| Model | GPT, 8 layers, d=512, 8 heads, context 512, dropout 0.1 | `timm:vit_tiny_patch16_224`, 224 px |
| Budget | 2000 steps, batch 64, warmup 500 | ≤20000 steps / 30 epochs, batch 128, warmup 1755 |
| Pilot metric | final `val_loss` | final `val_acc` |
| Hardware | 1× RTX 4090 per optimizer (Vast.ai) | same |

The TinyStories export (`scripts/export_tinystories_jsonl.py`) removed 6601
train stories whose stripped text exactly matches a validation story and 230
empty train stories. 2,112,888 train and 21,990 validation stories remain.
See [`tables/tinystories_export_manifest.json`](tables/tinystories_export_manifest.json).

The protocol is the strict FairBench mode
([STRICT_PROTOCOL](../../benchmark/STRICT_PROTOCOL.md)). It uses separate
tuning seeds (3, 4) and evaluation seeds (0–2) and runs the same LR grid
`[1e-4, 3e-4, 1e-3, 3e-3, 1e-2]` for every Adam-family method. Lion uses its
own grid `[1e-5 … 1e-3]`. Methods are paired by seed and compared with paired
t-tests and Holm correction within each declared family.

Each optimizer ran on its own machine
([`scripts/pilot/`](../../scripts/pilot/)). Seeded initial weights and data
order make shards pair exactly by seed. `merge_shards.py` recomputes the
statistics through the runner's own `_record_strict_significance` code. Wall
times come from different machines and are **not** comparable across
optimizers.

Source: commit `d106960`, plus the then-uncommitted pilot scripts. The
deleted PDFs listed in the shard provenance were excluded from the sync on
purpose; they are not source changes.

Methods:

- `adamw`
- `psilogic`: real detector
- `psilogic_none`: same arithmetic, gamma=0
- `psilogic_constant`: trust fixed at 0.99
- `psilogic_delayed`: detector trust applied with delay
- `lion`

## Pilot (exploratory, 3 seeds, 156 runs)

All runs finished without failure. All Adam-family methods selected
lr=3e-3 (NLP) and 3e-4 (ViT). Lion selected 3e-4 (NLP) and 1e-4 (ViT). No
selected LR lies on a grid boundary.

| Method | NLP val_loss ↓ (mean ± sd) | ViT val_acc ↑ (mean ± sd) |
| --- | ---: | ---: |
| psilogic | **0.6142** ± 0.0033 | 0.5302 ± 0.0053 |
| psilogic_delayed | 0.6150 ± 0.0006 | 0.5273 ± 0.0038 |
| adamw | 0.6164 ± 0.0018 | 0.5253 ± 0.0069 |
| psilogic_none | 0.6176 ± 0.0043 | 0.5270 ± 0.0047 |
| psilogic_constant | 0.6196 ± 0.0092 | 0.5278 ± 0.0065 |
| lion | 0.7297 ± 0.0020 | **0.5443** ± 0.0081 |

Paired differences, psilogic minus baseline. Negative values favour
psilogic for loss; positive values favour psilogic for accuracy.

| Arena | Baseline | Family | Δ | 95% CI | p Holm |
| --- | --- | --- | ---: | --- | ---: |
| NLP | adamw | primary | −0.0022 | [−0.0070, +0.0025] | 0.42 |
| NLP | psilogic_none | primary | −0.0034 | [−0.0063, −0.0006] | 0.14 |
| ViT | adamw | primary | +0.0049 | [−0.0040, +0.0137] | 0.42 |
| ViT | psilogic_none | primary | +0.0032 | [−0.0195, +0.0259] | 0.61 |
| NLP | psilogic_constant | trust controls | −0.0054 | [−0.0204, +0.0095] | 1.0 |
| NLP | psilogic_delayed | trust controls | −0.0008 | [−0.0101, +0.0086] | 1.0 |
| ViT | psilogic_constant | trust controls | +0.0024 | [−0.0055, +0.0103] | 1.0 |
| ViT | psilogic_delayed | trust controls | +0.0029 | [−0.0185, +0.0243] | 1.0 |
| NLP | lion | secondary | −0.1155 | [−0.1194, −0.1116] | 0.0001 |
| ViT | lion | secondary | −0.0141 | [−0.0290, +0.0007] | 0.055 |

No comparison against the Adam-family baselines is significant. In NLP,
psilogic was ahead of adamw and psilogic_none on all 3 seeds. That direction
motivated the confirmation.

In ViT, Lion is the best method by about 1.4 accuracy points. Psilogic's gap
to the Adam-family methods is small and uncertain. ViT was not confirmed
further.

## Confirmation (pre-registered, NLP, 10 seeds, 40 runs)

The plan [`strict_nlp_confirm.PLAN.md`](../../benchmark/configs/strict_nlp_confirm.PLAN.md)
and the config [`strict_nlp_confirm.json`](../../benchmark/configs/strict_nlp_confirm.json)
were frozen before execution:

- config SHA256 `7ee9d8b6…faafff3d`
- plan SHA256 `28851b02…89b9440696`

The run used new seeds 100–109 and LR 3e-3, frozen from pilot tuning. The
primary metric was `test_loss`, evaluated once at the final checkpoint.

- Primary family: psilogic vs adamw and vs psilogic_none, Holm α=0.05.
- Control: psilogic vs psilogic_constant.

All 40 runs finished without failure.

| Method | test_loss (mean ± sd) |
| --- | ---: |
| psilogic_constant | **0.6113** ± 0.0019 |
| adamw | 0.6130 ± 0.0023 |
| psilogic | 0.6136 ± 0.0023 |
| psilogic_none | 0.6138 ± 0.0033 |

| Baseline | Family | Δ (psilogic − baseline) | 95% CI | p Holm | psilogic better |
| --- | --- | ---: | --- | ---: | ---: |
| adamw | primary | +0.0007 | [−0.0010, +0.0023] | 0.78 | 3/10 seeds |
| psilogic_none | primary | −0.0001 | [−0.0027, +0.0025] | 0.91 | 6/10 seeds |
| psilogic_constant | control | **+0.0023** | [+0.0013, +0.0033] | **0.0006** | **0/10 seeds** |

The pilot direction did not replicate. The primary comparisons show no
effect. The confidence intervals are about ±0.002 wide, roughly the size of
the pilot effect, so this run would likely have detected an effect of that
size. A non-significant result is not an equivalence claim: no equivalence
margin was pre-registered.

The only significant result goes against the detector. Damping every step
by a constant 1% beats the adaptive detector on every seed.

## Interpretation

- **The detector adds nothing measurable at this scale.** Against both
  AdamW and same-arithmetic gamma=0, the effect is zero within about ±0.002
  loss.
- **The constant-trust win is most likely an LR effect.** Under Adam,
  constant trust 0.99 is equivalent to a 1% smaller LR. The shared grid
  steps by about 3×, so lr=3e-3 may sit slightly above the true optimum for
  every Adam-family method. **Confirmed on 2026-12-08** in
  [screen 2](SCREEN2_2026-12-08.md): constant trust equals AdamW at the same
  effective step, and AdamW at 2.4e-3 beats every method run at 3e-3.
- **Pilots with 3 seeds can mislead.** NLP psilogic led on all 3 pilot
  seeds, and the lead vanished on 10 fresh seeds. Future claims should start
  from a pre-registered confirmation.
- **Lion is task-dependent.** It is clearly the best in ViT and clearly the
  worst in NLP at its tuned LR.

## Limitations

- There is one small recipe per arena and a fixed short budget (NLP 2000
  steps). Behaviour at larger scale, with longer training or with unstable
  training was not tested.
- LR is the only tuned hyperparameter. The grid is coarse, about 3× per
  step.
- ViT was not confirmed. Its pilot has only 3 seeds.
- Each optimizer ran on a different RTX 4090 host, so wall time is not
  compared.

## Decision

Following ROADMAP "Decision after the pilot": *persistent failure to beat
tuned step scaling supports a documented limitation or a separately named
revised method.* The current detector is documented as giving no real-data
benefit over tuned AdamW. Spending more on larger confirmations of the same
mechanism is not justified. A future detector must first show an advantage
over constant trust and a finer LR grid before more GPU budget is used.

## Files

- [`tables/pilot/`](tables/pilot/): merged pilot `summary.csv` (every run),
  `aggregate.csv`, `lr_sweep.csv` (every tuning run), `significance.csv`,
  `comparison_families.json`, `shards.json`.
- [`tables/confirm/`](tables/confirm/): the same files for the confirmation,
  without an LR sweep.
- Raw per-shard archives with logs, curves, resolved configs, provenance and
  source snapshots. They are kept outside the
  repository because of their size and are available on request.

Reproduce one shard on a GPU host from the repository root:

```bash
scripts/pilot/run_shard.sh psilogic 6                    # pilot, NLP + ViT
NLP_TEMPLATE=benchmark/configs/strict_nlp_confirm.json SKIP_VIT=1 \
  scripts/pilot/run_shard.sh psilogic 3                  # confirmation
python scripts/pilot/merge_shards.py --out merged/ shards/nlp_*
```

Total GPU cost for both stages: about US$11.6 on Vast.ai.
