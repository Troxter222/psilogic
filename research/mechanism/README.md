# Production-detector mechanism experiments

[Observed CPU pilot](PILOT_2026-11-06.md) records six synthetic scenarios,
separate LR tuning, all seven variants, and both favorable and unfavorable
results. It does not establish a general advantage over AdamW.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/mechanism/run.py \
  --output-dir research/mechanism/results/my_pilot
python research/mechanism/analyze.py research/mechanism/results/my_pilot
```

Run from the repository root. The runner needs PyTorch and NumPy; analysis
also needs Matplotlib. Each output directory must be new or empty. Raw local
runs are ignored by Git; the driver, summary report, and reviewed figure are
retained in the repository.

The runner uses production moments/detector through the isolated scalar
controls in `benchmark/fairbench/research_optimizers.py`. Independent
trajectories share oracle noise per seed but have their own states. Offline
matched-state diagnostics reconstruct the same-arithmetic undamped direction
and evaluate candidate next steps on the known population objective; these
extra evaluations never enter training. No convergence theorem is claimed.

The fixed synthetic oracle has stationary Gaussian noise, changing noise
variance, zero-mean asymmetric finite noise, deliberate aligned norm spikes,
a moving quadratic optimum, and coupled blocks. The last two stress cases
are explicitly distinct from a fixed unbiased-noise model. Parameters are
two one-element tensors, so the full detector can apply different block
multipliers. Tensor partitioning remains a limitation to investigate.

[Strict real-data protocol](../../benchmark/STRICT_PROTOCOL.md) and
[theoretical agent task](../prompts/GPT6_ASTRA_THEORY.md) describe subsequent
work. Larger real-data experiments have not been executed here.
