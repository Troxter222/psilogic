# ΨLogic

> **Research artifact — negative result.** A pre-registered strict evaluation
> (10-seed TinyStories confirmation plus follow-up screens) found **no benefit
> over AdamW with a tuned learning rate**. After warmup the detector's trust is
> a near-constant ~0.98, so ΨLogic behaves like AdamW with a ~2% smaller LR.
> The package works and is tested, but we do not recommend it as an AdamW
> replacement. See the [real-data report](research/real_data/REAL_DATA_PILOT_2026-12-07.md),
> the [follow-up screen](research/real_data/SCREEN2_2026-12-08.md) and Section 7
> of [the paper](PAPER.md).

PyTorch optimizer that scales Adam updates using gradient-norm statistics and
gradient-momentum disagreement. It uses the standard PyTorch optimizer interface.

Alpha, v0.6. Paper: [arXiv:2607.16268](https://arxiv.org/abs/2607.16268).
PyPI: [`psilogic`](https://pypi.org/project/psilogic/).

```
Ψ_{t+1} = Ψ_t − η · trust_t · m̂_t / (√v̂_t + ε)

trust_t = 1 − min(γ_t · P · w_t · chaos_t, max_cancel)
          └───────────────────────────────────────────┘
                       Active Cancellation
```

`trust_t` multiplies the Adam step. `γ` controls damping strength together with
`p_ext` and the detector signal; `max_cancel` caps the withheld fraction.

## Install

Python ≥ 3.9, PyTorch ≥ 1.9. Triton optional (fused CUDA step).

```bash
pip install psilogic
pip install "psilogic[cuda]"           # Triton fused step (Linux/Windows + CUDA)
pip install "psilogic[integrations]"   # HuggingFace Trainer + Lightning
pip install "psilogic[hf]"             # HuggingFace only
pip install "psilogic[benchmark]"      # FairBench deps
pip install "psilogic[deepspeed]"      # DeepSpeed (experimental)
pip install "psilogic[all]"            # everything + dev tools
```

Core package depends on `torch` only. `cuda` enables `use_fused_cuda=True` when
available. Dev extras: [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick start

```python
import torch
import torch.nn as nn
from psilogic import PsiLogic

model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
opt = PsiLogic(model.parameters(), lr=1e-3)
x, y = torch.randn(32, 128), torch.randint(0, 10, (32,))

for _ in range(100):
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
```

Schedulers, grad clip, AMP, DDP, `state_dict` — same as Adam.

```python
# Before
from torch.optim import AdamW
optimizer = AdamW(model.parameters(), lr=1e-3)

# After
from psilogic import PsiLogic
optimizer = PsiLogic(model.parameters(), lr=1e-3)
```

From v0.6, bare `PsiLogic(...)` has `agc_clip=0.0` and `grad_centralize=False`.
For task defaults use `PsiLogicNLP` / `PsiLogicGPT` / `PsiLogicViT` /
`PsiLogicWhisper`, or `PsiLogic.auto(model)`, or pass the kwargs yourself.

Tested with: AMP / bf16, DDP, grad accumulation, `torch.compile`, foreach +
fused CUDA. FSDP / DeepSpeed are experimental.

**Evidence:** under the [strict protocol](benchmark/STRICT_PROTOCOL.md)
(separate tuning/test seeds, frozen plans, mechanism controls) the detector
showed no effect against tuned AdamW (test-loss Δ +0.0007, Holm p=0.78) or
against the same arithmetic with cancellation off (Δ −0.0001, p=0.91). A
constant trust of 0.99 beat it on 10/10 seeds, and a finer LR grid showed that
this is a plain learning-rate effect. Two revised detectors (two-sided
centered trust, gradient spike guard) also gave no benefit. The older saved
H100 snapshots show no consistent quality advantage and a 1.02–1.10×
wall-time cost. Details: [PAPER.md](PAPER.md), Section 7.

## How it works

```
Ψ_{t+1} = Ψ_t − η · trust_t · m̂_t / (√v̂_t + ε)           ← Adam, scaled by trust
trust_t = 1 − min(γ_t · P · w_t · chaos_t, max_cancel)    ← cancellation
```

`w_t` is the chaos warmup gain, `γ_t` is γ after the optional cosine schedule,
`P` is `p_ext`. `max_cancel` is capped at 0.99 internally, so `trust` never
reaches zero. The Adam term above is the default; with `lion_mode=True` the
same `trust` scales the Lion sign-momentum step instead.

Chaos is a signal in `[0, 1]` combining a normalized gradient-norm statistic
with gradient-momentum disagreement. It is a heuristic, not a convergence test.

```
gn_t = ‖∇_t‖₂ / √numel

t = 1 (init):   ḡ_1 = gn_1,   fast_1 = slow_1 = 1

t ≥ 2 (EMA update):
  ḡ_t     = 0.99 · ḡ_{t-1} + 0.01 · gn_t
  r_t     = gn_t / (ḡ_t + ε)
  fast_t  = 0.90 · fast_{t-1} + 0.10 · r_t
  slow_t  = 0.99 · slow_{t-1} + 0.01 · r_t

ratio_t = fast_t / (slow_t + ε)

excess_t   = σ( k · (ratio_t − 1) ),   k = 4 / max(tau_scale − 1, 0.25)
disagree_t = ½ · (1 − cos(∇_t, m_{t-1}))          (0 at t = 1)
chaos_t    = tanh(slow_t) · (½ · excess_t + ½ · disagree_t)
```

With `adaptive_tau=False`: `excess_t = σ( 4 · (slow_t / chaos_tau − 1) )`.

Schedules:

```
w_t = 0                                          if t ≤ warmup
    = min(1, (t − warmup) / max(1, warmup // 4)) otherwise

warmup = chaos_warmup                            if chaos_warmup ≥ 0
       = max(500, T // 20)                       if chaos_warmup = -1 and T > 0
       = 200                                     if chaos_warmup = -1 and T = 0

γ_t = γ · ½ · (1 + cos(π · min(t / T, 1)))       if gamma_T_max = T > 0
    = γ                                          otherwise
```

`gamma_auto=True` additionally scales γ down when `slow_t < 0.1` (floor at 10%
of γ). Chaos also fades on its own when gradients go quiet (`tanh(slow) → 0`).

Larger detector values reduce trust; as the signal tends to zero, trust tends
to 1. During warmup, cancellation is inactive. The Adam update still includes
any configured weight decay. Full writeup:
[arXiv:2607.16268](https://arxiv.org/abs/2607.16268), [PAPER.md](PAPER.md).

| Flag | Meaning |
|:-----|:--------|
| `gamma` | Damping strength before amplification, schedules and the cancellation cap |
| `p_ext` | Chaos amplification |
| `max_cancel` | Hard cap on the withheld fraction |
| `adaptive_tau` / `tau_scale` | Sharpness of the fast/slow excess gate |
| `chaos_tau` | Gate threshold when `adaptive_tau=False` |
| `chaos_warmup` | Steps before chaos turns on (`-1` = auto) |
| `gamma_T_max` | Cosine γ decay horizon in steps (`0` = off) |
| `agc_clip` | Adaptive grad clip (`0` = off) |
| `grad_centralize` | Subtract spatial mean from grads |
| `use_fused_cuda` | Triton fused step if CUDA+Triton present |

## Benchmarks

### Strict real-data evaluation (Dec 2026, RTX 4090)

GPT 8×512 on TinyStories, 2000 steps, pre-registered 10-seed confirmation
(seeds 100–109), test loss at the final checkpoint, all methods at the
pilot-selected LR 3e-3.

| Method | Test loss ↓ | Δ vs ΨLogic | Holm p |
|:-------|------------:|:------------|-------:|
| Constant trust 0.99 | **0.6113 ± 0.0019** | better on 10/10 seeds | 0.0006 |
| AdamW | 0.6130 ± 0.0023 | ΨLogic +0.0007 | 0.78 |
| ΨLogic | 0.6136 ± 0.0023 | — | — |
| ΨLogic, cancellation off | 0.6138 ± 0.0033 | ΨLogic −0.0001 | 0.91 |

In the follow-up screen, AdamW at LR 2.4e-3 beat AdamW, constant trust and
both revised detectors run at 3e-3.
Tables, per-run CSVs and plans: [`research/real_data/`](research/real_data/).

### Saved H100 snapshots (historical)

Two saved H100 snapshots. The June table is the reference; September is a
partial run labeled as a fusion evaluation. Different software, selected LRs
and missing per-run backend traces prevent isolating the effect of fusion.

Paper CSVs (Jun 2026, pre-fusion):
[`aggregate.csv`](benchmark/results/full/aggregate.csv),
[`significance.csv`](benchmark/results/full/significance.csv),
[`config.json`](benchmark/results/full/config.json).
Fused re-run (24 Sep 2026):
[`aggregate.csv`](benchmark/results/fused_h100/aggregate.csv),
[`significance.csv`](benchmark/results/fused_h100/significance.csv),
[`PROOF.md`](benchmark/results/fused_h100/PROOF.md).
Pre-FairBench archive: [`OLD_RESULTS.md`](docs/history/OLD_RESULTS.md).

Historical shared protocol: stage-1 LR sweep (500 steps, 7 LRs), stage-2 2000 steps,
3 seeds, intended identical init per seed, bf16 AMP, `grad_clip=1.0`. Saved
analyzers used Welch tests; PAPER.md supersedes them with paired/Holm audits.
June stack: PyTorch 2.4.1+cu124. September stack: PyTorch 2.8.0+cu128, CUDA 12.8.

### Quality — paper reference (Jun 2026, pre-fusion)

| Arena | Task | Metric | Adam | AdamW | Lion | ΨLogic | vs best baseline |
|:------|:-----|:-------|:----:|:-----:|:----:|:------:|:----------------:|
| NLP | GPT / TinyStories | PPL ↓ | 13.66 ± 0.22 | 8.17 ± 0.08 | 21.04 ± 1.41 | **7.79 ± 0.18** | −4.7% vs AdamW |
| NLP | GPT / TinyStories | Val loss ↓ | 2.614 ± 0.016 | 2.101 ± 0.010 | 3.045 ± 0.068 | **2.053 ± 0.023** | −2.3% vs AdamW |
| ViT | ViT-Tiny / CIFAR-100 | Acc ↑ | 0.079 ± 0.003 | 0.223 ± 0.002 | 0.213 ± 0.002 | **0.244 ± 0.006** | +9.4% vs AdamW |
| ResNet | ResNet-18 / Tiny ImageNet | Acc ↑ | 0.172 ± 0.004 | 0.219 ± 0.005 | 0.205 ± 0.007 | **0.222 ± 0.001** | +1.4% vs AdamW |
| Diffusion | DDPM / CelebA 64×64 | MSE ↓ | **0.01987 ± 0.00006** | **0.01987 ± 0.00006** | 0.02175 ± 0.00025 | 0.02009 ± 0.00045 | +1.1% vs AdamW |

These are descriptive historical means. The current paper audit uses paired
primary-outcome tests with Holm correction across comparisons. None of the
four reference comparisons against AdamW meets the adjusted 0.05 threshold;
the earlier unadjusted significance stars are superseded. Bold marks the
best observed mean, not statistical significance. [Audit details](PAPER.md).

### Quality — fused re-run (24 Sep 2026, H100)

Saved FairBench fusion-evaluation snapshot; exact backend traces are absent. LR sweep winners moved (ViT AdamW/ΨLogic
landed at 3.2e-5, Lion at 1e-5; June had 3.2e-4 / 1e-4). ViT peak VRAM is
~5.5 GB here vs ~1.2 GB in June, so this is not a bit-exact replay of the
paper table.

| Arena | Metric | AdamW | Lion | ΨLogic | vs AdamW |
|:------|:-------|------:|-----:|-------:|:---------|
| NLP | PPL ↓ | 8.20 ± 0.20 | 20.50 ± 1.29 | **8.15 ± 0.16** | −0.6% |
| ViT | Acc ↑ | 0.283 ± 0.005 | **0.305 ± 0.004** | 0.267 ± 0.007 | −5.4% |
| ResNet | Acc ↑ | 0.221 ± 0.005 | 0.208 ± 0.005 | 0.221 ± 0.002 | −0.3% |

The paired/Holm paper audit does not establish an NLP or ResNet advantage
against AdamW. ViT is worse (adjusted p=0.0294). A nonsignificant difference
does not establish equivalence. Diffusion did not run: local CelebA was a flat
JPEG folder, and the historical dataset loader rejected missing annotations.

### Wall time (H100, ΨLogic / AdamW)

Target: ≤1.25× AdamW on the FairBench ViT wall clock. September clears it.

| Arena | Jun 2026 pre-fusion | Sep 2026 fused | Sep AdamW | Sep ΨLogic |
|:------|--------------------:|---------------:|----------:|-----------:|
| NLP | 1.20× | **1.10×** | 20.2 s | 22.2 s |
| ViT | 1.79× | **1.02×** | 114.4 s | 117.2 s |
| ResNet | 1.42× | **1.04×** | 35.9 s | 37.2 s |
| Diffusion | 1.77× | — | — | — |

Peak VRAM on the fused run stays within ~1% of AdamW (NLP ~459 MB, ViT ~5.5 GB,
ResNet ~858 MB).

`scripts/profile_optimizer.py` on the same H100, TinyViTLike ~202k params, is
launch-bound and is not the FairBench claim: fused median step 1.37 ms vs
AdamW 0.60 ms (2.27×). Profile locally:

```bash
python scripts/profile_optimizer.py
```

GTX 1650 (Turing, Aug 2026) — TinyViTLike, ~202k params. Launch-bound; not the
Ampere target, don't treat this as the FairBench overhead claim.

| Path | Median step | vs AdamW |
|:-----|------------:|:--------:|
| AdamW `foreach=True` | 1.045 ms | 1.00× |
| ΨLogic foreach | 2.124 ms | 2.03× |
| ΨLogic fused (multi-tensor) | 2.047 ms | 1.96× |

## API

```python
from psilogic import PsiLogic

optimizer = PsiLogic(
    params,
    lr=1e-3,
    betas=(0.9, 0.999),
    weight_decay=1e-4,
    gamma=0.05,
    p_ext=1.0,
    adaptive_tau=True,
    tau_scale=2.0,
    max_cancel=0.05,
    chaos_warmup=-1,           # -1 = auto: max(500, steps // 20)
    agc_clip=0.0,              # off by default; presets may enable
    grad_centralize=False,
    gamma_T_max=0,             # cosine γ decay over N steps (0 = off)
    use_foreach=True,
    use_fused_cuda=True,       # set False to debug
)
```

```python
from psilogic import PsiLogicNLP, PsiLogicGPT, PsiLogicViT, PsiLogicWhisper, PsiLogic

optimizer = PsiLogicNLP(model.parameters(), lr=3e-4, gamma_T_max=total_steps)
optimizer = PsiLogicGPT(model.parameters(), lr=3e-4, gamma_T_max=total_steps)
optimizer = PsiLogicViT(model.parameters(), lr=1e-3, gamma_T_max=total_steps)
optimizer = PsiLogicWhisper(model.parameters(), lr=1e-5, gamma_T_max=total_steps)
optimizer = PsiLogic.auto(model, total_steps=len(loader) * epochs)
```

| Task | Helper / preset | `lr` | `gamma` | Notes |
|:-----|:----------------|:----:|:-------:|:------|
| Image classification | `PsiLogicViT` / `vision_defaults` | `1e-3` | ~0.04 | Mild AGC + GC on |
| NLP fine-tuning | `PsiLogicNLP` / `nlp_defaults` | `3e-4`–`5e-4` | ~0.03 | Set `gamma_T_max=total_steps` |
| LM from scratch | `PsiLogicGPT` / `gpt_scratch_defaults` | `3e-4` | ~0.02 | No AGC/GC |
| Audio / Whisper | `PsiLogicWhisper` / `whisper_defaults` | `1e-5` | ~0.02 | Gentler on conv front-ends |

```python
from psilogic import debug, get_chaos_metrics

print(debug.chaos_stats(optimizer))
# get_chaos_metrics(optimizer.state[param])
```

## Integrations

```bash
pip install "psilogic[integrations]"
```

```python
from psilogic.integrations.hf import psilogic_trainer_class
Trainer = psilogic_trainer_class()
Trainer(model=model, args=training_args, ...)

import lightning as L
from psilogic.integrations.lightning import configure_psilogic, ChaosMonitorCallback

class LitModel(L.LightningModule):
    def configure_optimizers(self):
        return configure_psilogic(self.model, lr=3e-4, total_steps=10_000)

trainer = L.Trainer(callbacks=[ChaosMonitorCallback(log_every_n_steps=100)])
```

`configure_psilogic` returns an optimizer, not a Trainer. Examples:
[`examples/`](examples/), [`examples/README.md`](examples/README.md).

Paper FairBench output: [`benchmark/results/full/`](benchmark/results/full/).
Fused H100 re-run: [`benchmark/results/fused_h100/`](benchmark/results/fused_h100/).
Root `results/` and `benchmark/results/local_full/` are local scratch.
`./scripts/run_fairbench.sh` is a longer local recipe (5 seeds / 5000 steps / fp16),
not the paper protocol.

## Reproduce

```bash
git clone https://github.com/Troxter222/psilogic
cd psilogic
pip install -e ".[benchmark]"
pip install -r benchmark/requirements.txt

./scripts/run_fairbench.sh   # optional long run

cd benchmark
python -m fairbench.download --data-root ./data
python -m fairbench --data-root ./data --output-dir results/full
python -m fairbench.analysis --output-dir results/full --metric val_acc --higher-better

# smoke test, no downloads
python -m fairbench --smoke-test --device cpu --no-amp --num-workers 0
```

Details: [`benchmark/README.md`](benchmark/README.md).

## Notes

- API matches Adam/AdamW loops; the update is Adam scaled by a chaos-gated
  `trust` factor. v0.6 bare defaults = no AGC / no grad centralization.
- Chaos has its own warmup (`chaos_warmup=-1` → `max(500, steps // 20)`); during
  it `trust = 1`; configured weight decay still applies. LR schedulers work as usual.
- FairBench wall time with `psilogic[cuda]` on H100 (24 Sep 2026) is 1.02–1.10×
  AdamW. The June 1.2–1.8× figures are the pre-fusion run. A tiny-model
  microbench can still look like ~2×; that is not the FairBench claim.
- Disable fusion: `PsiLogic(..., use_fused_cuda=False)`.
- v0.6 breaking: bare constructor no longer enables AGC / grad centralization.
  Use helpers or kwargs. See [CHANGELOG.md](CHANGELOG.md).
- Contributing / security: [CONTRIBUTING.md](CONTRIBUTING.md),
  [SECURITY.md](SECURITY.md).

## Research documents

The active [research direction](research/RESEARCH_DIRECTION.md) and
[roadmap](ROADMAP.md) prioritize detector controls and strict small pilots
before scaling. A separate [GPT-6 Astra agent task](research/prompts/GPT6_ASTRA_THEORY.md)
covers the next theoretical investigation; no new detector theorem is claimed.

The [strict real-data pilot and confirmation](research/real_data/REAL_DATA_PILOT_2026-12-07.md)
(TinyStories GPT and CIFAR-100 ViT, pre-registered 10-seed NLP confirmation)
found no benefit of the detector over tuned AdamW or over the same optimizer
with the detector disabled; a constant 0.99 trust was better.

The [convergence notes](research/convergence/README.md) include the assumptions,
proofs, counterexamples and exact scope of the Lean checks. The main result
covers an Adam configuration with decay and preprocessing disabled, bounded
observations and a sufficiently small step; it does not certify the benchmark
presets or prove an advantage over AdamW.

The [combined article](output/pdf/paper_unified.pdf) joins that analysis with
the empirical paper. Build instructions are in
[research/unified/README.md](research/unified/README.md).
The [publication notes](research/publication/README.md) record the editorial
checks and distinguish them from the original experiment and proof-audit logs.

## Citation

```bibtex
@misc{sultonov2026psilogic,
      title={PsiLogic: Chaos-Aware Active Cancellation for Adam with a Fair Cross-Domain Benchmark},
      author={Ali Sultonov},
      year={2026},
      eprint={2607.16268},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2607.16268},
}
```

## License

MIT © 2026 Ali (Troxter222) — [LICENSE](LICENSE).

Also: [CHANGELOG.md](CHANGELOG.md) · [ROADMAP.md](ROADMAP.md) ·
[PAPER.md](PAPER.md) · [OLD_RESULTS.md](docs/history/OLD_RESULTS.md).
