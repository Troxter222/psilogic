"""Source snapshots and resolved per-run records, separate from historical CSVs."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import math
import platform
import subprocess
import zipfile
from pathlib import Path

import torch

from .strict_data import file_sha256


def json_value(value):
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_value(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def source_manifest(output_dir):
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    versions = {}
    for name in ("torch", "torchvision", "numpy", "timm", "psilogic", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    paths = sorted(
        {
            path
            for folder in ("psilogic", "benchmark/fairbench", "research/mechanism")
            for path in (root / folder).rglob("*.py")
        }
    )
    snapshot = Path(output_dir) / "source_snapshot.zip"
    with zipfile.ZipFile(snapshot, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root))
    payload = dict(
        commit=git("rev-parse", "HEAD"),
        working_tree_status=git("status", "--short"),
        tracked_diff=git("diff", "HEAD", "--", "psilogic", "benchmark/fairbench"),
        source_sha256={str(p.relative_to(root)): file_sha256(p) for p in paths},
        snapshot_sha256=file_sha256(snapshot),
        versions=versions,
        python=platform.python_version(),
        platform=platform.platform(),
        cuda_runtime=torch.version.cuda,
    )
    write_json(Path(output_dir) / "provenance.json", payload)
    return payload


def optimizer_manifest(optimizer, strict):
    return dict(
        implementation=f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        backend="scalar" if strict else "unobserved (requested flags in groups)",
        param_groups=[
            {
                **{k: v for k, v in group.items() if k != "params"},
                "parameter_shapes": [list(p.shape) for p in group["params"]],
                "parameter_dtypes": [str(p.dtype) for p in group["params"]],
            }
            for group in optimizer.param_groups
        ],
    )
