#!/usr/bin/env python3
"""Merge per-optimizer strict shards into one result directory.

Each shard is a complete strict run of one optimizer on one arena (see
``prepare_config.py``). This script concatenates their CSVs, adds a ``shard``
column, and recomputes the declared comparison families with
``BenchmarkRunner._record_strict_significance`` itself, so the statistics are
the same code path as a single unsharded run.

Shards on different machines differ in hardware: compare quality metrics, not
wall time, across shards.

Usage::

    python scripts/pilot/merge_shards.py --out results/pilot_merged results/shards/*
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.fairbench.metrics import CSVLogger  # noqa: E402
from benchmark.fairbench.runner import BenchmarkRunner  # noqa: E402

CSV_FILES = ("summary.csv", "aggregate.csv", "lr_sweep.csv")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("shards", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=False)
    seeds: list[int] | None = None
    evaluate_test: bool | None = None
    # arena -> optimizer -> metric -> seed -> value, as BenchmarkRunner builds it.
    finals: dict[str, dict[str, dict[str, dict[int, float]]]] = {}
    shard_info = []

    for name in CSV_FILES:
        merged = CSVLogger(str(args.out / name))
        for shard in args.shards:
            for row in read_rows(shard / name):
                merged.append({"shard": shard.name, **row})

    for shard in args.shards:
        cfg = json.loads((shard / "config.json").read_text())
        shard_seeds = list(cfg.get("seeds") or cfg["train"]["seeds"])
        if seeds is None:
            seeds, evaluate_test = shard_seeds, bool(cfg.get("evaluate_test", False))
        elif shard_seeds != seeds or bool(cfg.get("evaluate_test", False)) != evaluate_test:
            raise SystemExit(f"{shard}: seeds/evaluate_test differ from other shards")
        failure = shard / "failure.json"
        shard_info.append(
            {
                "shard": shard.name,
                "arenas": cfg["arenas"],
                "optimizers": cfg["optimizers"],
                "failure": json.loads(failure.read_text()) if failure.is_file() else None,
            }
        )
        for row in read_rows(shard / "summary.csv"):
            if row["failed"] == "True":
                continue
            metrics = finals.setdefault(row["arena"], {}).setdefault(row["optimizer"], {})
            for key, value in row.items():
                if key.startswith("final_") and value not in ("", None):
                    x = float(value)
                    if math.isfinite(x):
                        metrics.setdefault(key[len("final_") :], {})[int(row["seed"])] = x

    shim = SimpleNamespace(
        cfg=SimpleNamespace(
            evaluate_test=evaluate_test,
            seeds=seeds,
            logging=SimpleNamespace(output_dir=str(args.out)),
        ),
        stats_csv=CSVLogger(str(args.out / "significance.csv")),
        _strict_comparisons=sorted(finals.items()),
    )
    BenchmarkRunner._record_strict_significance(shim)  # type: ignore[arg-type]
    (args.out / "shards.json").write_text(json.dumps(shard_info, indent=2) + "\n")
    print(f"Merged {len(args.shards)} shards -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
