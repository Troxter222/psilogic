"""Exploratory fixed-trust control with the production warmup/ramp.

The value .98 was chosen after the NLP pilot, not preregistered evidence.
Public optimizers and existing experiments retain their behavior.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from benchmark.fairbench.optimizers import build_optimizer
from benchmark.fairbench.provenance import source_manifest, write_json
from benchmark.fairbench.research_optimizers import ResearchPsiLogic, research_kwargs
from research.mechanism.run import SCENARIOS, trajectory, write_csv

METHODS = ("adamw", "psilogic_none", "psilogic_scheduled_constant", "psilogic")


class ScheduledConstantTrust(ResearchPsiLogic):
    """Fixed damping magnitude, using exactly the supplied production warmup gain."""

    def __init__(self, params, *, constant_trust=0.98, **kwargs):
        super().__init__(params, variant="constant", constant_trust=constant_trust, **kwargs)

    def _apply_decay_and_trust(self, param, raw_grad, state, **kwargs):
        super()._apply_decay_and_trust(param, raw_grad, state, **kwargs)
        group = self._active_research_group
        applied = torch.full_like(
            state["soft_chaos"], 1 - kwargs["chaos_gain"] * (1 - group["constant_trust"])
        )
        state["computed_trust"] = applied.clone()
        state["applied_trust"] = applied.clone()
        state["research_cap_hit"] = torch.zeros_like(applied)
        return applied


def factory(name, params, **kwargs):
    if name == "psilogic_scheduled_constant":
        return ScheduledConstantTrust(
            params,
            lr=kwargs["lr"],
            weight_decay=kwargs["weight_decay"],
            constant_trust=0.98,
            **research_kwargs(kwargs["detector_warmup"]),
        )
    return build_optimizer(name, params, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        parser.error("Use a new empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config = {
        "steps": 400,
        "warmup": 50,
        "lrs": [0.003, 0.01, 0.03, 0.1, 0.3],
        "tuning_seeds": [203, 204],
        "seeds": list(range(300, 310)),
        "methods": METHODS,
        "scenarios": SCENARIOS,
        "constant_trust": 0.98,
        "inference": "exploratory; trust chosen after NLP pilot; no confirmation claim",
        "deterministic_scenarios": ["aligned_norm_spike", "useful_reversal"],
        "selection": "mean population loss over final fifth; same LR budget per method",
    }
    write_json(output / "config.json", config)
    source_manifest(output)
    tuning, summary = [], []
    for scenario in SCENARIOS:
        for method in METHODS:
            candidates = []
            for lr in config["lrs"]:
                scores = []
                for seed in config["tuning_seeds"]:
                    metrics, _ = trajectory(
                        scenario, method, lr, seed, 400, 50, optimizer_factory=factory
                    )
                    tuning.append(
                        dict(scenario=scenario, method=method, lr=lr, seed=seed, **metrics)
                    )
                    scores.append(metrics["score"])
                # Failed candidates cannot win by dropping failed seeds.
                candidates.append((float(np.mean(scores)), lr))
            score, lr = min(candidates)
            if not math.isfinite(score):
                write_json(output / "tuning.json", tuning)
                raise RuntimeError(f"No finite candidate: {scenario}/{method}")
            boundary = lr in (min(config["lrs"]), max(config["lrs"]))
            for seed in config["seeds"]:
                metrics, rows = trajectory(
                    scenario, method, lr, seed, 400, 50, True, optimizer_factory=factory
                )
                summary.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        lr=lr,
                        seed=seed,
                        lr_boundary=boundary,
                        **metrics,
                    )
                )
                write_csv(output / f"{scenario}_{method}_{seed}.csv", rows)
            write_json(output / "summary.json", summary)
            write_json(output / "tuning.json", tuning)
            print(f"{scenario}/{method}: LR={lr:g}, boundary={boundary}", flush=True)
    # Paired descriptive differences, including every declared scenario.
    comparisons = []
    for scenario in SCENARIOS:
        full = {
            r["seed"]: r for r in summary if r["scenario"] == scenario and r["method"] == "psilogic"
        }
        for base in METHODS[:-1]:
            controls = {
                r["seed"]: r for r in summary if r["scenario"] == scenario and r["method"] == base
            }
            differences = [full[s]["score"] - controls[s]["score"] for s in config["seeds"]]
            comparisons.append(
                {
                    "scenario": scenario,
                    "baseline": base,
                    "detector_mean": float(np.mean([r["score"] for r in full.values()])),
                    "baseline_mean": float(np.mean([r["score"] for r in controls.values()])),
                    "paired_mean_difference": float(np.mean(differences)),
                    "paired_sd": float(np.std(differences, ddof=1)),
                    "wins": sum(d < 0 for d in differences),
                    "any_lr_boundary": any(
                        r["lr_boundary"] for r in [*full.values(), *controls.values()]
                    ),
                    "deterministic": scenario in config["deterministic_scenarios"],
                }
            )
    write_json(output / "comparisons.json", comparisons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
