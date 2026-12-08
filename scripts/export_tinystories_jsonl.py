#!/usr/bin/env python3
"""Export TinyStories train/validation to the JSONL files strict NLP expects.

Writes ``train.jsonl`` and ``validation.jsonl`` (one ``{"text": story}`` per
line) plus ``export_manifest.json`` recording the exact Hugging Face dataset
revision. Pass that revision to the strict config as ``dataset_revision``.

Strict mode rejects any exact (stripped-text) duplicate between train and the
held-out validation stories. This exporter removes such stories from *train*
only, so nothing from evaluation leaks into training, and records how many were
removed. Empty stories are skipped (strict mode rejects them) and counted.

Usage::

    python scripts/export_tinystories_jsonl.py --out-dir benchmark/data/tinystories
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = "roneneldan/TinyStories"


def story_key(text: str) -> str:
    """Same normalization strict_data uses for exact duplicate detection."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="benchmark/data/tinystories")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--revision", default=None, help="Dataset commit; default: latest.")
    args = parser.parse_args(argv)

    from datasets import load_dataset
    from huggingface_hub import HfApi

    sha = HfApi().dataset_info(args.repo, revision=args.revision).sha
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, int] = {}

    validation = load_dataset(args.repo, split="validation", revision=sha)
    val_keys = set()
    written = empty = 0
    with (out / "validation.jsonl").open("w", encoding="utf-8") as stream:
        for row in validation:
            text = row["text"]
            if not text or not text.strip():
                empty += 1
                continue
            val_keys.add(story_key(text))
            stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            written += 1
    stats.update(validation_written=written, validation_empty_skipped=empty)

    train = load_dataset(args.repo, split="train", revision=sha)
    written = empty = overlap = 0
    with (out / "train.jsonl").open("w", encoding="utf-8") as stream:
        for row in train:
            text = row["text"]
            if not text or not text.strip():
                empty += 1
                continue
            if story_key(text) in val_keys:
                overlap += 1
                continue
            stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            written += 1
    stats.update(
        train_written=written,
        train_empty_skipped=empty,
        train_removed_exact_validation_duplicates=overlap,
    )

    manifest = {
        "repo": args.repo,
        "revision": sha,
        "duplicate_rule": "train stories whose stripped-text SHA256 matches any "
        "validation story are removed from train; validation is unchanged",
        **stats,
    }
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
