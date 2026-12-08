# Frozen plan: strict NLP screen 2 (LR effect, revised detectors, high LR)

Frozen before execution on 2026-12-08. Config: `strict_nlp_screen2.json`;
each arm overrides `fixed_lrs` through `scripts/pilot/prepare_config.py --fixed-lr`.

- **purpose**: (1) test whether constant trust's confirmation win is a plain
  LR effect; (2) screen two revised detector variants; (3) screen behaviour at
  2x the tuned LR, where instabilities should be more common.
- **motivation** (diagnosis of the 2026-12-07 logs): after warmup the current
  detector's trust is 0.9805 +- 0.001 in NLP and ViT, flat over time and
  uncorrelated with loss jumps (|r| <= 0.13), i.e. effectively a constant ~2%
  step reduction after step 500.
- **metric**: final `val_loss`; `evaluate_test=false` (screening, no test use)
- **seeds**: 200-204, disjoint from all earlier seeds (0-4, 100-109)
- **recipe**: unchanged from the confirmation (GPT 8x512, TinyStories, 2000 steps)

## Arms (12 x 5 seeds = 60 runs)

| Block | Arms |
| --- | --- |
| A, LR curve | adamw at 0.0024, 0.0027, 0.00297, 0.003, 0.0033; psilogic_constant (0.99) at 0.003 |
| B, revised at 0.003 | psilogic_centered, psilogic_spikeguard |
| C, high LR 0.006 | adamw, psilogic, psilogic_centered, psilogic_spikeguard |

`psilogic_centered`: trust = clip(1 - 0.05 z, 0.9, 1.1), z = detector signal
standardized by its own EMA mean/variance (beta 0.98). Mean trust ~ 1.
`psilogic_spikeguard`: no damping; a tensor gradient above 3x its own running
norm (EMA 0.99, after 100 steps) is rescaled before the moments. Related prior
art: spike-aware Adam with momentum reset (SPAM, 2025).
All constants were fixed a priori and are not tuned here.

## Analysis (paired by seed, two-sided t-test, Holm within family)

- **A (descriptive)**: adamw LR curve; psilogic_constant@0.003 vs
  adamw@0.00297 (same effective step; weight decay is 0).
- **B (4 tests)**: centered and spikeguard each vs adamw@0.003 and vs the
  adamw arm with the lowest mean in block A. Picking that arm on the same
  seeds favours AdamW, so the test is conservative.
- **C (3 tests)**: psilogic, centered, spikeguard vs adamw@0.006.
- **promising**: lower mean loss and Holm p < 0.05. Screening only: a
  promising variant needs its own frozen 10-seed `test_loss` confirmation
  before any claim. With 5 seeds a null result is weak evidence of no effect.
- **reporting**: all 60 runs, including failures and divergences.
- Arms run on three different RTX 4090 hosts; wall time is not compared.
