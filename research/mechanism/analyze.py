"""Render all synthetic pilot trajectories and paired descriptive differences."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    summary_path = args.directory / "summary.json"
    rows = json.loads(summary_path.read_text())
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    comparisons = []
    for scenario in scenarios:
        full = {
            r["seed"]: r for r in rows if r["scenario"] == scenario and r["method"] == "psilogic"
        }
        for baseline in ("adamw", "psilogic_none", "psilogic_constant", "psilogic_delayed"):
            base = {
                r["seed"]: r for r in rows if r["scenario"] == scenario and r["method"] == baseline
            }
            seeds = sorted(set(full) & set(base))
            differences = [full[s]["score"] - base[s]["score"] for s in seeds]
            comparisons.append(
                {
                    "scenario": scenario,
                    "baseline": baseline,
                    "seeds": seeds,
                    "mean_score_difference": float(np.mean(differences)),
                    "sd_score_difference": float(np.std(differences, ddof=1)),
                    "full_mean_score": float(np.mean([full[s]["score"] for s in seeds])),
                    "baseline_mean_score": float(np.mean([base[s]["score"] for s in seeds])),
                    "any_lr_boundary": any(
                        full[s]["lr_boundary"] or base[s]["lr_boundary"] for s in seeds
                    ),
                    "inference": "descriptive exploratory pilot; no corrected superiority or equivalence claim",
                }
            )
    payload = {
        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "comparisons": comparisons,
    }
    (args.directory / "paired_comparisons.json").write_text(json.dumps(payload, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ("psilogic_none", "psilogic_constant", "psilogic", "psilogic_delayed")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, scenario in zip(axes.flat, scenarios):
        for method in methods:
            subset = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            curves = []
            for row in subset:
                path = args.directory / f"{scenario}_{method}_{row['seed']}.csv"
                with path.open() as stream:
                    curves.append([float(r["loss"]) for r in csv.DictReader(stream)])
            curves = np.asarray(curves)
            mean = curves.mean(axis=0)
            low, high = np.quantile(curves, [0.16, 0.84], axis=0)
            x = np.arange(1, len(mean) + 1)
            ax.plot(
                x,
                np.maximum(mean, 1e-20),
                label=(method[9:] if method.startswith("psilogic_") else method),
            )
            ax.fill_between(x, np.maximum(low, 1e-20), np.maximum(high, 1e-20), alpha=0.12)
        ax.set(
            title=scenario.replace("_", " "),
            xlabel="Update",
            ylabel="Population loss",
            yscale="log",
        )
        ax.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(
        "Production detector: independently tuned synthetic trajectories (mean, 16–84% seed band)"
    )
    fig.savefig(args.directory / "trajectories.png", dpi=150)
    plt.close(fig)
    for row in comparisons:
        if row["baseline"] == "psilogic_constant":
            print(f"{row['scenario']}: full minus constant = {row['mean_score_difference']:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
