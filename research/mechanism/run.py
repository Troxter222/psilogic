"""CPU mechanism pilot using the production detector, not an oracle trust.

Independent trajectories tune LR on separate seeds. Matched-state diagnostics
compare hypothetical next steps offline; they never control a training update.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.fairbench.optimizers import build_optimizer
from benchmark.fairbench.probe import psilogic_chaos_metrics
from benchmark.fairbench.provenance import source_manifest, write_json
from psilogic._chaos import effective_warmup

METHODS = (
    "adamw",
    "psilogic_none",
    "psilogic_constant",
    "psilogic",
    "psilogic_delayed",
    "psilogic_norm_only",
    "psilogic_disagree_only",
)
SCENARIOS = (
    "stationary_noise",
    "variance_switch",
    "asymmetric_noise",
    "aligned_norm_spike",
    "useful_reversal",
    "coupled_blocks",
)


def population(x, q, center):
    z = x - center
    return float(0.5 * z @ q @ z)


def trajectory(
    scenario,
    method,
    lr,
    seed,
    steps,
    warmup,
    record=False,
    *,
    optimizer_factory=None,
    variance_window=None,
):
    if variance_window is not None:
        start, end, multiplier = variance_window
        if not (0 <= start < end <= steps and math.isfinite(multiplier) and multiplier > 0):
            raise ValueError("Invalid variance window.")
        if scenario != "variance_switch":
            raise ValueError("variance_window requires variance_switch.")
    generator = torch.Generator().manual_seed(seed)
    q = torch.diag(torch.tensor([1.0, 8.0]))
    if scenario == "coupled_blocks":
        q = torch.tensor([[1.0, -0.9], [-0.9, 1.0]])
    # Two one-element tensors deliberately expose nonuniform block damping.
    params = [torch.nn.Parameter(torch.tensor([v])) for v in (2.0, -1.0)]
    optimizer = (optimizer_factory or build_optimizer)(
        method,
        params,
        lr=lr,
        weight_decay=0.0,
        strict=True,
        detector_warmup=warmup,
        constant_trust=0.99,
    )
    rows, losses, matched = [], [], []
    for step in range(steps):
        x = torch.cat([p.detach() for p in params])
        center = torch.zeros(2)
        if scenario == "useful_reversal" and step >= steps // 2:
            center = torch.tensor([-1.0, 1.0])
        h = q @ (x - center)
        noise = 0.5 * torch.randn(2, generator=generator)
        if scenario == "variance_switch":
            start, end, multiplier = variance_window or (steps // 3, 2 * steps // 3, 8.0)
            noise *= multiplier if start <= step < end else 0.1
        elif scenario == "asymmetric_noise":
            # P(+0.5)=.9, P(-4.5)=.1 -> zero mean, finite variance.
            noise = torch.where(torch.rand(2, generator=generator) < 0.9, 0.5, -4.5)
        elif scenario in {"aligned_norm_spike", "useful_reversal"}:
            noise.zero_()
        grad = h + noise
        if scenario == "aligned_norm_spike" and step in {steps // 3, 2 * steps // 3}:
            grad *= 30.0  # Biased oracle stress case, not an unbiased-noise claim.
        for param, g in zip(params, grad):
            param.grad = g.reshape_as(param).clone()
        optimizer.step()
        next_x = torch.cat([p.detach() for p in params])
        value = population(next_x, q, center)
        if not math.isfinite(value):
            return {"score": float("inf"), "failed": True}, rows
        losses.append(value)
        row = {"step": step + 1, "loss": value, "lr": lr}
        if method.startswith("psilogic"):
            # Moments are from this exact state and current gradient, with the
            # production epsilon convention. Only candidate trust is replaced.
            directions = []
            trusts = []
            for param, group in ((p, optimizer.param_groups[0]) for p in params):
                state = optimizer.state[param]
                t = state["t"]
                b1, b2 = group["betas"]
                direction = state["m"] / (state["v"].sqrt() + group["eps"])
                direction = direction * math.sqrt(1 - b2**t) / (1 - b1**t)
                directions.append(direction)
                trusts.append(float(state["applied_trust"]))
            direction = torch.cat(directions)
            base = population(x - lr * direction, q, center)
            constant = population(x - 0.99 * lr * direction, q, center)
            benefit = base - value
            matched.append(benefit)
            row.update(
                matched_base_loss=base,
                matched_constant_loss=constant,
                matched_gate_benefit=benefit,
                linear_progress=float(h @ direction),
                trust_mean=float(np.mean(trusts)),
                trust_min=min(trusts),
                trust_max=max(trusts),
            )
            if record:
                # Offline labels only: population gradient/Hessian never feed training.
                gain = effective_warmup(step + 1, 0, warmup)
                scheduled = 1.0 - 0.02 * gain
                scheduled_loss = population(x - scheduled * lr * direction, q, center)
                curvature = float(direction @ q @ direction)
                optimum = (
                    max(0.95, min(1.0, float(h @ direction) / (lr * curvature)))
                    if curvature > 0
                    else 1.0
                )
                row.update(
                    matched_scheduled98_loss=scheduled_loss,
                    matched_vs_scheduled98_benefit=scheduled_loss - value,
                    matched_uniform95_benefit=base
                    - population(x - 0.95 * lr * direction, q, center),
                    oracle_uniform_trust=optimum,
                    oracle_uniform_loss=population(x - optimum * lr * direction, q, center),
                )
        if record:
            rows.append(row)
    tail = losses[-max(1, steps // 5) :]
    return {
        "score": float(np.mean(tail)),
        "final_loss": losses[-1],
        "failed": False,
        "matched_mean_benefit": float(np.mean(matched)) if matched else None,
        "matched_helpful_fraction": float(np.mean(np.array(matched) > 0)) if matched else None,
        "last_detector_metrics": psilogic_chaos_metrics(optimizer),
    }, rows


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="research/mechanism/results/pilot")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    parser.add_argument("--tuning-seeds", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1, 0.3])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    args = parser.parse_args(argv)
    if set(args.seeds) & set(args.tuning_seeds):
        parser.error("Tuning and evaluation seeds must be disjoint.")
    if args.steps <= args.warmup or args.warmup < 0:
        parser.error("Require steps > warmup >= 0.")
    if any(not math.isfinite(lr) or lr <= 0 for lr in args.lrs):
        parser.error("Learning rates must be finite and positive.")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        parser.error("Use a new empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    source_manifest(output)
    write_json(output / "config.json", vars(args))
    summary, tuning = [], []
    for scenario in args.scenarios:
        for method in METHODS:
            candidates = []
            for lr in sorted(set(args.lrs)):
                scores = []
                for seed in args.tuning_seeds:
                    metrics, _ = trajectory(scenario, method, lr, seed, args.steps, args.warmup)
                    tuning.append(
                        dict(scenario=scenario, method=method, lr=lr, seed=seed, **metrics)
                    )
                    scores.append(metrics["score"])
                candidates.append((float(np.mean(scores)), lr))
            score, best_lr = min(candidates)
            boundary = best_lr in (min(args.lrs), max(args.lrs))
            for seed in args.seeds:
                metrics, rows = trajectory(
                    scenario, method, best_lr, seed, args.steps, args.warmup, True
                )
                summary.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        seed=seed,
                        lr=best_lr,
                        lr_boundary=boundary,
                        tuning_score=score,
                        **metrics,
                    )
                )
                write_csv(output / f"{scenario}_{method}_{seed}.csv", rows)
            print(
                f"{scenario}/{method}: lr={best_lr:g}, tuning score={score:.5g}, boundary={boundary}",
                flush=True,
            )
        write_json(output / "summary.json", summary)
        write_json(output / "tuning.json", tuning)
    lines = [
        "# Production-detector CPU pilot",
        "",
        "Exploratory synthetic results; not evidence of a general advantage over AdamW.",
        "LR selected separately per method/scenario on disjoint tuning seeds.",
        "Score = mean population loss in the final fifth of the trajectory.",
        "Boundary LR winners require grid expansion before confirmation.",
        "Matched-state benefits are offline diagnostics, not independent training comparisons.",
        "Aligned norm spikes use a biased rescaling oracle; useful_reversal changes the objective.",
        "",
        "| Scenario | Method | LR | Mean score ± SD | LR boundary |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for scenario in args.scenarios:
        for method in METHODS:
            group = [r for r in summary if r["scenario"] == scenario and r["method"] == method]
            scores = [r["score"] for r in group]
            lines.append(
                f"| {scenario} | {method} | {group[0]['lr']:g} | {np.mean(scores):.6g} ± {np.std(scores, ddof=1) if len(scores) > 1 else 0:.3g} | {group[0]['lr_boundary']} |"
            )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
