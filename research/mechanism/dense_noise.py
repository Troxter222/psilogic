"""Frozen exploratory follow-up: denser LR search and shifted noise windows."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from benchmark.fairbench.provenance import source_manifest, write_json
from research.mechanism.matched_trust import METHODS, factory
from research.mechanism.run import trajectory, write_csv


def main(
    *, methods=METHODS, optimizer_factory=factory, reference="psilogic", seed_offset=0
):
    if reference not in methods or len(set(methods)) != len(methods):
        raise ValueError("Require unique methods including the reference.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    if output.exists() and any(output.iterdir()):
        parser.error("Use a new empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = {
        "steps": 400,
        "warmup": 50,
        "lrs": [0.003, 0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.11, 0.14, 0.2, 0.3],
        "tuning_seeds": [s + seed_offset for s in (403, 404, 405)],
        "evaluation_seeds": [s + seed_offset for s in range(500, 510)],
        "methods": methods,
        "reference": reference,
        "constant_trust": 0.98,
        "cases": {
            "stationary": None,
            "original_x8": [133, 266, 8.0],
            "early_x4": [80, 200, 4.0],
            "late_x12": [200, 320, 12.0],
        },
        "primary": "mean population loss over last 80 steps",
        "inference": "exploratory follow-up; scenarios motivated by earlier results",
        "multiplicity": f"Holm across all {4 * (len(methods) - 1)} paired comparisons; unadjusted 95% CIs",
        "gpu_gate": "At least 1% lower mean loss vs both AdamW and scheduled trust in all three noise windows, Holm p<.05 for those comparisons; no >1% regression vs either on stationary control. Exploratory allocation rule, not general superiority.",
        "boundary_policy": "flag; no automatic expansion or superiority claim at boundary",
    }
    write_json(output / "config.json", cfg)
    source_manifest(output)
    tuning, summary = [], []
    for case, window in cfg["cases"].items():
        scenario = "stationary_noise" if window is None else "variance_switch"
        for method in methods:
            candidates = []
            for lr in cfg["lrs"]:
                values = []
                for seed in cfg["tuning_seeds"]:
                    result, _ = trajectory(
                        scenario,
                        method,
                        lr,
                        seed,
                        400,
                        50,
                        optimizer_factory=optimizer_factory,
                        variance_window=window,
                    )
                    tuning.append(dict(case=case, method=method, lr=lr, seed=seed, **result))
                    values.append(result["score"])
                candidates.append((float(np.mean(values)), lr))
            score, lr = min(candidates)
            write_json(output / "tuning.json", tuning)
            if not math.isfinite(score):
                raise RuntimeError(f"No valid LR: {case}/{method}")
            boundary = lr in (min(cfg["lrs"]), max(cfg["lrs"]))
            for seed in cfg["evaluation_seeds"]:
                result, rows = trajectory(
                    scenario,
                    method,
                    lr,
                    seed,
                    400,
                    50,
                    True,
                    optimizer_factory=optimizer_factory,
                    variance_window=window,
                )
                summary.append(
                    dict(case=case, method=method, lr=lr, seed=seed, lr_boundary=boundary, **result)
                )
                write_csv(output / f"{case}_{method}_{seed}.csv", rows)
            write_json(output / "summary.json", summary)
            print(f"{case}/{method}: lr={lr:g}, boundary={boundary}", flush=True)
    comparisons = []
    for case in cfg["cases"]:
        full = {r["seed"]: r for r in summary if r["case"] == case and r["method"] == reference}
        for baseline in (method for method in methods if method != reference):
            base = {r["seed"]: r for r in summary if r["case"] == case and r["method"] == baseline}
            if any(r["failed"] for r in [*full.values(), *base.values()]):
                raise RuntimeError("Evaluation failures: retain records, do not drop failed seeds.")
            diff = np.array([full[s]["score"] - base[s]["score"] for s in cfg["evaluation_seeds"]])
            fm = float(np.mean([r["score"] for r in full.values()]))
            bm = float(np.mean([r["score"] for r in base.values()]))
            half = float(stats.t.ppf(0.975, 9) * stats.sem(diff))
            comparisons.append(
                {
                    "case": case,
                    "baseline": baseline,
                    "detector_mean": fm,
                    "baseline_mean": bm,
                    "relative_percent": 100 * (fm / bm - 1),
                    "difference": float(diff.mean()),
                    "ci95": [float(diff.mean() - half), float(diff.mean() + half)],
                    "p": float(stats.ttest_1samp(diff, 0).pvalue),
                    "wins": int(sum(diff < 0)),
                    "boundary": any(r["lr_boundary"] for r in [*full.values(), *base.values()]),
                }
            )
    previous = 0.0
    for i, r in enumerate(sorted(comparisons, key=lambda r: r["p"])):
        previous = max(previous, min(1.0, r["p"] * (len(comparisons) - i)))
        r["p_holm"] = previous
    write_json(output / "comparisons.json", comparisons)
    lines = [
        "# Dense LR / noise-window follow-up",
        "",
        "Exploratory synthetic CPU experiment. No neural-network or speed claim.",
        "Config and source snapshot frozen before execution. New tuning/evaluation seeds.",
        "Score: last-fifth population loss. Negative relative difference favors detector.",
        f"CI is unadjusted; Holm covers all {len(comparisons)} paired comparisons. Reference: {reference}.",
        "",
        "| Case | Baseline | Relative loss difference | Wins / 10 | Holm p | Boundary |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in comparisons:
        lines.append(
            f"| {r['case']} | {r['baseline']} | {r['relative_percent']:+.3f}% | {r['wins']} | {r['p_holm']:.4g} | {r['boundary']} |"
        )
    lines += [
        "",
        "The grid remains finite. All results, including negative cases, are retained.",
        "The late-noise window ends at step 320, just before the scoring interval.",
        "Inherited matched_constant_loss trajectory diagnostic uses .99, not the scheduled .98 control.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
