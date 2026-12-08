#!/usr/bin/env python3
"""Resolve a strict pilot template into a runnable per-shard config.

A shard is one optimizer on one arena. Every optimizer runs its own LR search
and shares per-seed initial weights through ``set_seed(seed)``, so shards are
independent; ``merge_shards.py`` recombines them for the declared statistics.

Only paths, the dataset revision, the optimizer list, the output directory,
DataLoader workers and (with ``--fixed-lr``) the arm's fixed LR change. ``num_workers`` must be identical across shards of
one arena because worker seeding affects data order.

``--cpu-smoke`` additionally shrinks the model and budgets: a plumbing check on
real data, never research evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--template", required=True)
    p.add_argument("--optimizer", required=True)
    p.add_argument("--output-dir", required=True, help="Run output dir (must not exist yet).")
    p.add_argument("--data-root", required=True)
    p.add_argument(
        "--tinystories-dir", help="Dir with train/validation.jsonl + export_manifest.json"
    )
    p.add_argument("--num-workers", type=int)
    p.add_argument("--fixed-lr", type=float, help="Run this optimizer at one fixed LR (no sweep).")
    p.add_argument("--out", required=True, help="Where to write the resolved config JSON.")
    p.add_argument("--cpu-smoke", action="store_true")
    args = p.parse_args(argv)

    cfg = json.loads(Path(args.template).read_text())
    (arena,) = cfg["arenas"]
    if args.optimizer not in cfg["optimizers"]:
        raise SystemExit(f"{args.optimizer} is not in the template's optimizer list")
    cfg["optimizers"] = [args.optimizer]
    cfg["logging"]["output_dir"] = args.output_dir
    if args.fixed_lr is not None:
        cfg["fixed_lrs"] = {arena: {args.optimizer: args.fixed_lr}}
    if args.num_workers is not None:
        cfg["hardware"]["num_workers"] = args.num_workers
    acfg = cfg["arena_configs"][arena]
    acfg["data_root"] = args.data_root
    if arena == "nlp":
        ts = Path(args.tinystories_dir)
        manifest = json.loads((ts / "export_manifest.json").read_text())
        acfg["extra"]["train_jsonl"] = str(ts / "train.jsonl")
        acfg["extra"]["validation_jsonl"] = str(ts / "validation.jsonl")
        acfg["extra"]["dataset_revision"] = f"{manifest['repo']}@{manifest['revision']}"

    if args.cpu_smoke:
        cfg["hardware"].update(device="cpu", amp=False)
        cfg["logging"].update(plots=False, log_every=5)
        cfg["detector_warmup"] = 5
        cfg["sweep"].update(explicit_grid=[1e-3], max_steps=12, max_epochs=1, optimizer_grids={})
        cfg["train"].update(max_steps=12, max_epochs=1, eval_every=6, warmup_steps=3)
        acfg["batch_size"] = 8
        if arena == "nlp":
            acfg["extra"].update(n_layer=1, n_embd=32, n_head=2, block_size=32, steps_per_epoch=12)
        else:
            acfg["extra"]["img_size"] = 32

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(cfg, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
