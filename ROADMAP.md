# ΨLogic roadmap

Updated 2026-12-07. Current software version: v0.6.0, alpha.

The next milestone is a reproducible answer to whether the implemented
cancellation detector adds useful information beyond learning-rate tuning.
The research protocol is in [RESEARCH_DIRECTION.md](research/RESEARCH_DIRECTION.md).
Large-model experiments follow this milestone.

## Evidence today

The audited saved results do not establish a general quality advantage over
AdamW. In the later H100 snapshot, NLP and ResNet differences are inconclusive;
ViT is worse. The older snapshot's AdamW comparisons do not pass the paper
revision's primary-outcome Holm correction. See [PAPER.md](PAPER.md), which
supersedes historical unadjusted significance claims.

The later full-run wall-time ratios are 1.02–1.10× AdamW. A separate saved
optimizer-only microbenchmark is 2.27×. These measure different quantities.
The two training snapshots also differ in software and selected LR, so they
do not isolate a kernel-fusion effect. Missing diffusion outcomes remain missing.

The old June quality gates are historical observations, not passed gates for
the current implementation. A nonsignificant difference is not an equivalence
result.

**Strict real-data result (2026-12-07): negative.** A pre-registered
10-seed TinyStories confirmation found no effect of the detector against
tuned AdamW (Δ test loss +0.0007, Holm p=0.78) or same-arithmetic gamma=0
(Δ −0.0001, p=0.91). Constant trust 0.99 beat the detector on 10/10 seeds
(p=0.0006). The 3-seed NLP+ViT pilot showed no significant
Adam-family difference either. A follow-up screen showed that win is a plain
LR effect and found no benefit from two revised detectors
([SCREEN2_2026-12-08.md](research/real_data/SCREEN2_2026-12-08.md)). See
[REAL_DATA_PILOT_2026-12-07.md](research/real_data/REAL_DATA_PILOT_2026-12-07.md).

## Milestones in order

| Milestone | Deliverable | Status |
| --- | --- | --- |
| 1. Strict experiment harness | Fixed architectures, separate tuning/test, full-corpus sampling, resolved configs and source snapshots | Implemented for NLP and ViT; 46 focused checks and synthetic end-to-end smoke passed |
| 2. Mechanism controls | Same-arithmetic gamma=0, constant trust, actual detector, delayed trust; component ablations | Implemented as scalar research variants outside the public optimizer API |
| 3. CPU mechanism pilot | Real detector on separately defined noise/stress cases, independent trajectories and offline matched-state diagnostics | Completed exploratory CPU pilot: 420 tuning + 210 evaluation runs; results under `research/mechanism/` |
| 4. Real-data pilot | One NLP and one ViT recipe, healthy tuned baselines, all seeds/failures/curves, measured cost and variance | Done 2026-12-07: 156 runs, no failures, no boundary LRs; no significant Adam-family difference ([report](research/real_data/REAL_DATA_PILOT_2026-12-07.md)) |
| 5. Confirmation | Freeze primary metric, useful effect, search budget, seeds and comparison families before execution | Done for NLP 2026-12-07: frozen plan, seeds 100–109, 40 runs; detector shows no benefit, constant trust is better (negative result) |
| 6. Detector theory | New rigorous result for the real detector with explicit assumptions and checks | Assigned through [GPT-6 Astra agent prompt](research/prompts/GPT6_ASTRA_THEORY.md); not performed by the implementation agent |
| 7. Scale and external replication | Broader models/tasks after a demonstrated mechanism or useful practical effect | Deferred |

Strict mode currently supports NLP and ViT. ResNet and diffusion retain their
legacy protocol and are rejected by `--strict`; this is an explicit coverage
limit. Research controls currently use scalar kernels. They do not establish
production fused performance.

## Immediate work

Steps 1–5 of the previous plan (CPU pilot, TinyStories export, real-data
pilot, frozen confirmation, comparison against AdamW and `psilogic_none`)
are complete; see the [real-data report](research/real_data/REAL_DATA_PILOT_2026-12-07.md).
The current detector did not beat tuned step scaling, so:

1. Document the negative result in the paper and README as a limitation of
   the current detector. Do not claim a quality or speed advantage.
2. Done 2026-12-08 ([screen 2](research/real_data/SCREEN2_2026-12-08.md)):
   constant trust's win is a pure LR effect; AdamW at 2.4e-3 beats every
   method at 3e-3. Two revised detectors (two-sided centered trust, gradient
   spike guard) gave no benefit, and no method rescued training at 2x LR.
3. Stop GPU spending on trust-scaling variants of this detector. A revised
   method is separately named, and its gate is a pre-registered win over
   AdamW tuned on a fine LR grid (and over constant trust).
4. Untested regimes that would need new evidence: longer training, larger
   models and low precision.

[Strict-mode instructions](benchmark/STRICT_PROTOCOL.md) include exact commands
and artifact definitions. The default protocol compares quality at a fixed
training budget. An optional time-to-target threshold must come from tuning;
unreached runs are recorded as censored, not dropped. A proposed practical
criterion is at least 10% less wall time to a declared quality target; it must
be fixed before confirmation and is not an established project outcome.

## Decision after the pilot

- A useful repeatable effect beyond both tuned baselines justifies a larger
  confirmation budget and a focused explanation of its operating regime.
- A favorable offline diagnostic without independent-trajectory benefit
  calls for further mechanism work; it does not justify an acceleration claim.
- Persistent failure to beat tuned step scaling supports a documented
  limitation or a separately named revised method. Preserve negative results.

The confirmation seed count comes from pilot variability and the minimum
useful effect. Ten seeds is a planning starting point, not proof of power.
Use paired differences, uncertainty intervals and declared multiple-testing
families. To claim equivalence, choose a practical margin and an appropriate
analysis in advance; `p > 0.05` is insufficient.

## Package stability

A future stable release requires a documented API, reliable checkpoint
migration, validated numerical behavior, tested supported integrations and
reproducible examples. Research claims have their own evidence gates.
Download counts, citations and being listed in another project's docs are
adoption outcomes, not prerequisites for API stability.

Keep changes scoped. New mechanism variants belong in research modules until
validated. Preserve historical CSVs and source/proof audit logs. Record new
results separately. After an evidence change, update README, PAPER and this
roadmap consistently; never transfer an old run's outcome to new code without
provenance.

[Implementation and validation record](research/IMPLEMENTATION_2026-11-06.md).
