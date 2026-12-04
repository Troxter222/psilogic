"""Exploratory CPU screen. Do not promote candidates from this small sample."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from benchmark.fairbench.provenance import source_manifest, write_json
from research.mechanism.predictive_gates import build_predictive
from research.mechanism.run import SCENARIOS, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    if output.exists() and any(output.iterdir()):
        parser.error("Require a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = {
        "steps": 400,
        "warmup": 50,
        "lrs": [0.003, 0.01, 0.03, 0.07, 0.1, 0.2, 0.3],
        "tuning_seeds": [1601, 1602],
        "evaluation_seeds": list(range(1700, 1705)),
        "methods": [
            "adamw",
            "psilogic_scheduled_constant",
            "psilogic_scheduled95",
            "psilogic",
            "psilogic_innovation",
            "psilogic_conflict",
        ],
        "scenarios": SCENARIOS,
        "primary": "mean population loss over final 80 steps",
        "cancellation_cap": 0.05,
        "innovation_ema_beta": 0.95,
        "selection": "Independent LR per method/scenario; equal budget; no dropping failures",
        "inference": "Exploratory screening only. Five evaluation seeds; deterministic cases are not five independent observations.",
        "followup": "No GPU promotion. Candidate for larger CPU replication only if >=1% better than AdamW and both fixed controls on >=2 stochastic cases, no >1% regression against AdamW on any stochastic case, and no selected LR boundary in comparisons. Deterministic cases are qualitative stress controls.",
    }
    write_json(output / "config.json", cfg)
    source_manifest(output)
    tuning, results = [], []
    for scenario in cfg["scenarios"]:
        for method in cfg["methods"]:
            candidates = []
            for lr in cfg["lrs"]:
                values = []
                for seed in cfg["tuning_seeds"]:
                    result, _ = trajectory(
                        scenario, method, lr, seed, 400, 50, optimizer_factory=build_predictive
                    )
                    tuning.append(
                        dict(scenario=scenario, method=method, lr=lr, seed=seed, **result)
                    )
                    values.append(result["score"])
                candidates.append((float(np.mean(values)), lr))
            best, lr = min(candidates)
            if not math.isfinite(best):
                write_json(output / "tuning.json", tuning)
                raise RuntimeError(f"No finite LR for {scenario}/{method}")
            for seed in cfg["evaluation_seeds"]:
                result, _ = trajectory(
                    scenario, method, lr, seed, 400, 50, optimizer_factory=build_predictive
                )
                results.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        lr=lr,
                        seed=seed,
                        boundary=lr in (min(cfg["lrs"]), max(cfg["lrs"])),
                        **result,
                    )
                )
            write_json(output / "tuning.json", tuning)
            write_json(output / "summary.json", results)
            print(f"{scenario}/{method}: lr={lr:g}", flush=True)
    comparisons = []
    for scenario in cfg["scenarios"]:
        for method in ("psilogic_innovation", "psilogic_conflict"):
            rows = [r for r in results if r["scenario"] == scenario and r["method"] == method]
            for base in cfg["methods"][:4]:
                controls = [r for r in results if r["scenario"] == scenario and r["method"] == base]
                if any(r["failed"] for r in rows + controls):
                    raise RuntimeError("Evaluation failure; raw records retained")
                a = np.array([r["score"] for r in rows])
                b = np.array([r["score"] for r in controls])
                comparisons.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "baseline": base,
                        "relative_percent": float(100 * (a.mean() / b.mean() - 1)),
                        "mean_difference": float((a - b).mean()),
                        "wins": int(sum(a < b)),
                        "boundary": any(r["boundary"] for r in rows + controls),
                    }
                )
    write_json(output / "comparisons.json", comparisons)
    lines = [
        "# Predictive gates: exploratory CPU screening",
        "",
        "No neural-network, significance, novelty or speed claim. Lower is better.",
        "",
        "| Scenario | Candidate | Baseline | Relative loss | Wins / 5 | Boundary |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for r in comparisons:
        lines.append(
            f"| {r['scenario']} | {r['method']} | {r['baseline']} | {r['relative_percent']:+.3f}% | {r['wins']} | {r['boundary']} |"
        )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
