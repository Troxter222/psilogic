# Frozen plan: strict NLP confirmation

Frozen before execution on 2026-12-07. Config: `strict_nlp_confirm.json`.

- **date**: 2026-12-07
- **purpose**: Confirm the NLP pilot direction (psilogic better than adamw and psilogic_none) on new seeds.
- **pilot**: strict_nlp_pilot, seeds 0-2, tuning seeds 3-4; all Adam-family methods selected lr=3e-3 (interior)
- **primary_metric**: test_loss at the final checkpoint, evaluated once per run
- **primary_family**: psilogic vs adamw, psilogic vs psilogic_none; paired by seed; two-sided; Holm alpha=0.05
- **control_family**: psilogic vs psilogic_constant
- **seeds**: 100-109, disjoint from pilot evaluation (0-2) and tuning (3-4) seeds
- **lr**: frozen from pilot tuning; no search in this run
- **excluded**: lion (pilot NLP clearly worse), psilogic_delayed (diagnostic, not needed for the primary question)
- **stopping**: all 40 runs are reported; failed runs stay in summary.csv

Pilot result that motivated this run (val_loss, seeds 0-2): psilogic 0.6142, adamw 0.6164,
psilogic_none 0.6176; psilogic - adamw = -0.0022 (Holm p=0.42), psilogic - psilogic_none = -0.0034
(Holm p=0.14). The pilot alone does not establish an effect.
