"""Replay saved detector runs and label local step usefulness offline.

Oracle labels never affect updates. This audit is retrospective and does not
estimate independent training performance of an oracle or a new algorithm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from benchmark.fairbench.provenance import source_manifest, write_json
from research.mechanism.matched_trust import factory
from research.mechanism.run import trajectory, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use an empty output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = json.loads((args.source / "config.json").read_text())
    saved = json.loads((args.source / "summary.json").read_text())
    write_json(
        args.output_dir / "config.json",
        {
            "source": str(args.source),
            "inference": "retrospective offline labels only",
            "label": "benefit of fixed uniform trust .95 vs no damping on same state",
            "exclude_steps_through": 62,
        },
    )
    source_manifest(args.output_dir)
    summary = []
    for old in saved:
        if old["method"] != "psilogic":
            continue
        case = old["case"]
        window = cfg["cases"][case]
        metric, rows = trajectory(
            "stationary_noise" if window is None else "variance_switch",
            "psilogic",
            old["lr"],
            old["seed"],
            cfg["steps"],
            cfg["warmup"],
            True,
            optimizer_factory=factory,
            variance_window=window,
        )
        if metric["failed"] or abs(metric["score"] - old["score"]) > 1e-12:
            raise RuntimeError(f"Replay differs: {case}/{old['seed']}")
        write_csv(args.output_dir / f"{case}_{old['seed']}.csv", rows)
        active = [r for r in rows if r["step"] > 62]
        damping = np.array([1 - r["trust_mean"] for r in active])
        helpful = np.array([r["matched_uniform95_benefit"] > 0 for r in active])
        # AUC via ranks, descriptive only: steps are strongly autocorrelated.
        from scipy.stats import rankdata

        positives = int(helpful.sum())
        negatives = len(active) - positives
        auc = None
        if positives and negatives:
            ranks = rankdata(damping)
            auc = float(
                (ranks[helpful].sum() - positives * (positives + 1) / 2) / (positives * negatives)
            )
        rho = float(spearmanr(damping, [r["matched_uniform95_benefit"] for r in active]).statistic)
        summary.append(
            {
                "case": case,
                "seed": old["seed"],
                "score_replay": metric["score"],
                "n_steps": len(active),
                "helpful_fraction": float(helpful.mean()),
                "auc": auc,
                "spearman": rho,
                "full_vs_scheduled98_mean": float(
                    np.mean([r["matched_vs_scheduled98_benefit"] for r in active])
                ),
                "full_vs_scheduled98_helpful_fraction": float(
                    np.mean([r["matched_vs_scheduled98_benefit"] > 0 for r in active])
                ),
            }
        )
    write_json(args.output_dir / "summary.json", summary)
    lines = [
        "# Retrospective signal usefulness audit",
        "",
        "All 40 trajectories replayed with the saved final score (absolute tolerance 1e-12).",
        "Oracle information is used only after each update. No gradient/oracle access is added to training.",
        "AUC labels: whether a uniform 5% smaller step improves the quadratic population objective at the same state.",
        "Detector uses per-tensor trust: uniform-label AUC is a diagnostic, not a complete evaluation of the vector gate.",
        "Temporal autocorrelation: no step-level significance test. Values below are means over trajectories.",
        "",
        "| Case | AUC (higher damping predicts helpful reduction) | Spearman | Full minus scheduled control benefit |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case in cfg["cases"]:
        group = [r for r in summary if r["case"] == case]
        auc = [r["auc"] for r in group if r["auc"] is not None]
        lines.append(
            f"| {case} | {np.mean(auc):.3f} | {np.mean([r['spearman'] for r in group]):+.3f} | {np.mean([r['full_vs_scheduled98_mean'] for r in group]):+.6g} |"
        )
    lines += [
        "",
        "Benefit = loss(scheduled .98 step) - loss(actual per-tensor detector step). Positive favors detector.",
        "This is a local matched-state diagnostic on detector trajectories; it is not final quality of independent methods.",
        "AUC near .5 alone does not establish absence of all useful information. No new method is validated here.",
    ]
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
