# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Opt-in strict NLP/ViT research protocol with separate tuning/test data,
  whole-story byte-corpus splits, fixed architectures, source snapshots and
  resolved per-run metadata. Real-data pilots have not yet been executed.
- Scalar research controls for zero, constant and delayed trust, component
  ablations, a production-detector CPU pilot, and a separate GPT-6 Astra
  theoretical-research agent prompt.
- Convergence manuscript, explicit assumptions, counterexamples, implementation
  traces, and recorded numerical and Lean checks.
- September H100 result snapshot and scripts for regenerating the empirical
  tables, figures, and combined article from saved measurements.

### Changed

- Prioritized mechanism checks before large-model scaling; synchronized the
  README's historical significance interpretation with the audited paper.
- CLI options now override loaded JSON only when explicitly supplied;
  training seeds serialize through TrainConfig. CPU profiling avoids CUDA
  calls even when a GPU is installed, and inactive detector probes stay zero.
- Clarified optimizer comments and API documentation without changing update
  equations, defaults, or executable code.
- Prepared research Markdown for GitHub and documented the scope of AI-assisted
  checks separately from external peer review and Lean verification.
- Updated the roadmap with the September results and excluded local lockfiles
  and PDF build intermediates from publication.

## [0.6.0] — 2026-08-26

### Changed

- **Safer drop-in defaults** — ``PsiLogic(params, lr=...)`` now uses
  ``agc_clip=0.0`` and ``grad_centralize=False`` (previously ``0.02`` / ``True``).
  FairBench NLP follow-ups showed AGC + centralize hurt TinyStories GPT-scratch
  vs AdamW; the bare drop-in wins on that setup. Opt back in via kwargs or
  task helpers (``PsiLogicNLP`` / ``PsiLogicViT`` / ``vision_defaults`` still
  enable mild AGC + centralize). ``gpt_scratch_defaults`` / ``PsiLogicGPT`` /
  FairBench NLP arena aligned with the bare defaults.

## [0.5.0] — 2026-07

### Added

- **Triton fused CUDA step** (`psilogic/_cuda/`) — optional backend that fuses
  grad centralization, Adam moments, chaos decay, and the param update into
  a small number of GPU kernels per tensor. Enabled by default when CUDA and
  Triton are available (`use_fused_cuda=True`); falls back to foreach then
  scalar automatically.
- **`pip install psilogic[cuda]`** — pulls Triton on Linux/Windows CUDA builds.
- **`tests/test_numerical_parity.py`** — verifies foreach and fused backends
  match the scalar reference path (fp32/bf16, all major hyperparameter flags).
- **`scripts/profile_optimizer.py`** — ViT-like step-time profiler and optional
  `torch.profiler` breakdown vs AdamW.

### Changed

- **Foreach chaos decay** — scalar shrinkage and quantum decay now use batched
  `torch._foreach_mul_` instead of a per-parameter Python loop (same math).
- Step dispatch order is now **fused → foreach → scalar**.

### Performance

- FairBench H100 numbers in README remain the pre-fusion baseline (Jun 2026).
  Re-run on GPU to refresh overhead after installing `[cuda]`:
  `python scripts/profile_optimizer.py` or `python -m fairbench --arena vit ...`
- Target with fused path: **≤1.25× AdamW** step time on ViT-like models
  (validated by `tests/test_step_overhead.py::test_gpu_fused_overhead` on CI GPU).

## [0.4.0] — 2026-06

### Added

- **Modular package layout** — the `psilogic.py` monolith is split into
  `optimizer.py`, `_chaos.py`, `presets.py`, `param_groups.py`,
  `convenience.py` with no public API breaks.
- **`psilogic.debug`** diagnostics module: `chaos_stats(optimizer)`,
  `norm_history(optimizer, model)`, `layer_norms(model)` and the per-parameter
  `get_chaos_metrics(state)` export.
- **`vit_param_groups`** — ViT split with per-group gamma (patch embed 0.005,
  attention 0.02, MLP 0.03), norm/bias without weight decay, and an optional
  `lion_blocks=True` mode that runs Lion sign-momentum on transformer blocks
  while patch embeddings stay on Adam.
- **`gpt_param_groups`** — from-scratch LM split: embeddings γ=0.005 with
  quantum decay disabled, transformer blocks γ=0.02, LM head γ=0.01.
  Weight-tied heads are handled without duplication.
- **Chaos warm-in** — `chaos_warmup=-1` now auto-scales to
  `max(500, total_steps // 20)` and the chaos gain ramps in linearly over a
  quarter of the warmup window instead of switching on abruptly
  (`_chaos.effective_warmup`).
- **`PsiLogic.auto(model)`** — zero-config constructor that infers the
  architecture (ViT / GPT / NLP encoder / CNN / generic) and applies the
  matching preset and parameter groups.
- **Auto-γ** (`gamma_auto=True`) — reduces gamma when the slow EMA signals
  convergence (`_chaos.auto_gamma`).
- **DDP chaos sync** (`sync_chaos_ddp=True`) — all-reduces fast/slow chaos
  signals across ranks so every rank damps identically.
- **Step-time profiling** (`profile_step_time=True`) — records
  `last_step_time_ms` and `step_time_ms_ema` on the optimizer.
- **`state_dict` schema v2** with transparent migration of v0.3-monolith
  checkpoints (missing group keys filled from defaults, missing chaos-state
  tensors re-initialized to neutral values); future schemas are rejected with
  a clear error.
- **Presets**: `whisper_defaults()` (speech fine-tuning) and
  `glue_defaults()` (encoder fine-tuning at GLUE scale).
- **Convenience classes** now accept a bare `nn.Module` and build their param
  groups automatically (`PsiLogicNLP`, `PsiLogicGPT`, `PsiLogicViT`); new
  `PsiLogicWhisper` preset class.
- **Integrations** — `psilogic.integrations.hf.create_psilogic_optimizer` /
  `psilogic_trainer_class()` for HuggingFace Transformers and
  `psilogic.integrations.lightning.configure_psilogic` /
  `ChaosMonitorCallback` for PyTorch Lightning. Both are import-safe without
  the corresponding framework installed.
- **Benchmark suite** — `benchmark/run_benchmark.py` gains `cifar10`
  (ResNet-18) and `nanogpt` (char-GPT / Tiny Shakespeare) arenas plus a
  `--preset vit` shortcut; new `benchmark/imagenet/train_imagenet.py`
  (DDP-ready, bf16 AMP, cosine LR) and `benchmark/run_all.py`
  (`--suite v1` one-command reproduction).
- **Tests** — new coverage for the ViT/GPT param-group splits, chaos warmup
  auto-scaling, gradient accumulation correctness, step-time overhead,
  state-dict migration, zero-config auto mode, debug utilities and the
  framework integrations.

### Changed

- Hyperparameter validation raises `ValueError` instead of `AssertionError`
  (library best practice; asserts are stripped under `python -O`).
- `benchmark/run_benchmark.py` imports `PsiLogic` from the package instead of
  carrying an inline copy, and reads Telegram credentials from the
  `PSILOGIC_TG_TOKEN` / `PSILOGIC_TG_CHAT` environment variables instead of
  hardcoded values.
- The benchmark LR scheduler is a local cosine-with-warmup implementation
  (drops the `transformers` dependency for non-HF arenas).
- `use_foreach=True` now degrades gracefully when `torch._foreach_*` ops are
  unavailable in the running PyTorch build.

### Compatibility

- No breaking public API changes versus 0.3.2. Checkpoints saved by 0.3.x
  load through the schema-v1 migration path.

## [0.3.2]

- Initial public PyPI release: monolithic `psilogic.py`, CIFAR-10 / SST-2 /
  WikiText-2 benchmark results, Zenodo DOI.
