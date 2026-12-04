# ΨLogic roadmap

Updated 2026-11-06. Current software version: v0.6.0, alpha.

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
result. No new real-data training result is claimed by the implementation work
below.

## Milestones in order

| Milestone | Deliverable | Status |
| --- | --- | --- |
| 1. Strict experiment harness | Fixed architectures, separate tuning/test, full-corpus sampling, resolved configs and source snapshots | Implemented for NLP and ViT; 46 focused checks and synthetic end-to-end smoke passed |
| 2. Mechanism controls | Same-arithmetic gamma=0, constant trust, actual detector, delayed trust; component ablations | Implemented as scalar research variants outside the public optimizer API |
| 3. CPU mechanism pilot | Real detector on separately defined noise/stress cases, independent trajectories and offline matched-state diagnostics | Completed exploratory CPU pilot: 420 tuning + 210 evaluation runs; results under `research/mechanism/` |
| 4. Real-data pilot | One NLP and one ViT recipe, healthy tuned baselines, all seeds/failures/curves, measured cost and variance | Config templates ready; strict real-data pilot not yet executed |
| 5. Confirmation | Freeze primary metric, useful effect, search budget, seeds and comparison families before execution | Pending pilot; no test-set tuning |
| 6. Detector theory | New rigorous result for the real detector with explicit assumptions and checks | Assigned through [GPT-6 Astra agent prompt](research/prompts/GPT6_ASTRA_THEORY.md); not performed by the implementation agent |
| 7. Scale and external replication | Broader models/tasks after a demonstrated mechanism or useful practical effect | Deferred |

Strict mode currently supports NLP and ViT. ResNet and diffusion retain their
legacy protocol and are rejected by `--strict`; this is an explicit coverage
limit. Research controls currently use scalar kernels. They do not establish
production fused performance.

## Immediate work

1. Run the CPU pilot and review both favorable and unfavorable cases. Expand
   any winning LR at a search-grid boundary before confirmatory claims.
2. Prepare complete TinyStories JSONL exports with a recorded revision; the
   old token cache cannot reconstruct story-level split provenance. Strict NLP
   rejects train/held-out exact duplicates and missing source information.
3. Run the real-data pilot from the documented configs, recording actual GPU
   memory/time before allocating a larger budget. Pilot runs keep
   `evaluate_test=false`; use tuning curves to make protocol decisions.
4. Freeze a confirmation config, use new seeds, and explicitly set
   `evaluate_test=true`. Test is evaluated once at the final checkpoint, never
   during LR search or for checkpoint selection.
5. Judge the detector against both standard AdamW and same-arithmetic
   `psilogic_none`. Constant and delayed trust diagnose signal timing;
   component ablations retain their original half weights.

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
