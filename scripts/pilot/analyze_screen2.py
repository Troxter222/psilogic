#!/usr/bin/env python3
"""Analyze strict NLP screen 2 exactly as frozen in strict_nlp_screen2.PLAN.md.

Input: directories that contain ``shards/nlp_OPTIMIZER_lrLR/`` (one per arm).
Arms are identified by their directory name, because the same optimizer
appears at several learning rates.

Usage::

    python scripts/pilot/analyze_screen2.py --out screen2_tables extracted/m1 extracted/m2 ...
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as st
from pathlib import Path

from scipy import stats

ARM_RE = re.compile(r"^nlp_(?P<opt>.+)_lr(?P<lr>[0-9.eE-]+)$")
METRIC = "final_val_loss"


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def load_arms(roots: list[Path]) -> tuple[dict[str, dict[int, float]], list[dict]]:
    arms: dict[str, dict[int, float]] = {}
    runs = []
    for root in roots:
        for shard in sorted((root / "shards").glob("nlp_*")):
            match = ARM_RE.match(shard.name)
            if not match:
                continue
            arm = f"{match['opt']}@{float(match['lr']):g}"
            for row in csv.DictReader((shard / "summary.csv").open()):
                value = row.get(METRIC, "")
                ok = row["failed"] == "False" and value not in ("", None)
                x = float(value) if ok else math.nan
                runs.append(
                    {"arm": arm, "machine": root.name, "seed": int(row["seed"]), "val_loss": x}
                )
                arms.setdefault(arm, {})[int(row["seed"])] = x
    return arms, runs


def paired(arms, a: str, b: str) -> dict:
    seeds = sorted(set(arms[a]) & set(arms[b]))
    diffs = [arms[a][s] - arms[b][s] for s in seeds]
    finite = [d for d in diffs if math.isfinite(d)]
    if len(finite) < 2 or len(finite) != len(diffs):
        return {"method": a, "baseline": b, "n": len(finite), "note": "non-finite or too few"}
    mean = st.mean(finite)
    sd = st.stdev(finite)
    p = float(stats.ttest_1samp(finite, 0.0).pvalue) if sd > 0 else 1.0
    half = float(stats.t.ppf(0.975, len(finite) - 1)) * sd / math.sqrt(len(finite))
    return {
        "method": a,
        "baseline": b,
        "n": len(finite),
        "mean_diff": mean,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "p": p,
        "method_better_seeds": sum(d < 0 for d in finite),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)

    arms, runs = load_arms(args.roots)
    summary = []
    for arm, by_seed in sorted(arms.items()):
        values = [v for v in by_seed.values() if math.isfinite(v)]
        summary.append(
            {
                "arm": arm,
                "n_finite": len(values),
                "n_total": len(by_seed),
                "mean": st.mean(values) if values else math.nan,
                "sd": st.stdev(values) if len(values) > 1 else math.nan,
            }
        )

    adamw_curve = ["adamw@0.0024", "adamw@0.0027", "adamw@0.00297", "adamw@0.003", "adamw@0.0033"]
    present = [a for a in adamw_curve if a in arms]
    best_adamw = min(present, key=lambda a: st.mean(arms[a].values()))

    families = {
        "A_descriptive": [("psilogic_constant@0.003", "adamw@0.00297")],
        "B_revised_at_0.003": [
            (m, b)
            for m in ("psilogic_centered@0.003", "psilogic_spikeguard@0.003")
            for b in ("adamw@0.003", best_adamw)
        ],
        "C_high_lr_0.006": [
            (m, "adamw@0.006")
            for m in ("psilogic@0.006", "psilogic_centered@0.006", "psilogic_spikeguard@0.006")
        ],
    }
    tests = []
    for family, pairs in families.items():
        rows = [
            paired(arms, a, b) | {"family": family} for a, b in pairs if a in arms and b in arms
        ]
        ps = [r["p"] for r in rows if "p" in r]
        for r, adj in zip([r for r in rows if "p" in r], holm(ps)):
            r["p_holm"] = adj if family != "A_descriptive" else math.nan
            r["promising"] = bool(family != "A_descriptive" and adj < 0.05 and r["mean_diff"] < 0)
        tests.extend(rows)

    for name, rows in (("runs.csv", runs), ("arms.csv", summary), ("tests.csv", tests)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (args.out / name).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "meta.json").write_text(json.dumps({"best_adamw_arm": best_adamw}, indent=2) + "\n")

    print("arm                         n   mean val_loss    sd")
    for r in summary:
        print(f"{r['arm']:<26} {r['n_finite']}/{r['n_total']}  {r['mean']:.5f}  {r['sd']:.5f}")
    print(f"\nbest adamw arm (block A): {best_adamw}\n")
    for r in tests:
        if "p" not in r:
            print(r["family"], r["method"], "vs", r["baseline"], r.get("note"))
            continue
        print(
            f"{r['family']:<20} {r['method']:<26} vs {r['baseline']:<14} "
            f"d={r['mean_diff']:+.5f} [{r['ci95_low']:+.5f},{r['ci95_high']:+.5f}] "
            f"p={r['p']:.4f} p_holm={r['p_holm']:.4f} better {r['method_better_seeds']}/{r['n']}"
            f"{'  PROMISING' if r['promising'] else ''}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
