"""Deterministic splits and full-corpus byte windows for the strict protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stratified_split(targets, seed=1729, val_fraction=0.1):
    """Indices independent of training seed, preserving each class's proportion."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train, val = [], []
    for label in np.unique(targets):
        indices = np.flatnonzero(targets == label)
        rng.shuffle(indices)
        n = max(1, int(round(len(indices) * val_fraction)))
        if n >= len(indices):
            raise ValueError("Each class needs at least two examples for a split.")
        val.extend(indices[:n].tolist())
        train.extend(indices[n:].tolist())
    return sorted(train), sorted(val)


class ByteWindows(Dataset):
    """Full-corpus random train starts, or fixed nonoverlapping eval windows.

    Train randomness comes from the per-run seeded torch RNG (including worker
    seeding). No future values or signals from another trajectory are used.
    Evaluation consumes all complete windows and drops only the final tail.
    """

    def __init__(self, data, block_size, length=None):
        if block_size <= 0 or len(data) < block_size + 1:
            raise ValueError("Corpus is too short for one input/target window.")
        self.data = data
        self.block_size = block_size
        self.random = length is not None
        self.length = int(length) if self.random else (len(data) - 1) // block_size
        if self.length <= 0:
            raise ValueError("Window count must be positive.")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.random:
            start = int(torch.randint(len(self.data) - self.block_size, ()).item())
        else:
            start = index * self.block_size
        chunk = np.asarray(self.data[start : start + self.block_size + 1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1].copy()), torch.from_numpy(chunk[1:].copy())


def _stories(path):
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("text"), str)
                or not row["text"].strip()
            ):
                raise ValueError(f"{path}:{line_number}: expected a nonempty JSON text field.")
            # Normalization is only for exact duplicate detection, not training text.
            key = hashlib.sha256(row["text"].strip().encode("utf-8")).hexdigest()
            yield line_number, key, row["text"].encode("utf-8") + b"\n\n"


def _write_story_splits(root, train_jsonl, heldout, heldout_keys, tuning_keys):
    counts = {"train": 0, "tuning": 0, "test": 0}
    indices = {"tuning": [], "test": []}
    with (root / "train.bin").open("wb") as stream:
        for _, key, content in _stories(train_jsonl):
            if key in heldout_keys:
                raise ValueError("Exact story duplicate between train and held-out data.")
            stream.write(content)
            counts["train"] += 1
    for split in indices:
        with (root / f"{split}.bin").open("wb") as stream:
            for line, key, content in heldout:
                if (key in tuning_keys) == (split == "tuning"):
                    stream.write(content)
                    counts[split] += 1
                    indices[split].append(line)
    return counts, indices


def _publish_cache_file(staged_path, path, expected_hash):
    # Leave verified files in place so earlier callers can keep their memory maps.
    if path.is_file() and file_sha256(path) == expected_hash:
        return
    try:
        staged_path.replace(path)
    except PermissionError:
        # A concurrent caller may have published and opened the same file.
        if not path.is_file() or file_sha256(path) != expected_hash:
            raise


def prepare_story_splits(extra, data_root):
    """Stream explicit JSONL exports; split official validation by whole story.

    Inputs are user-declared dataset exports. Revision and byte hashes are
    recorded; this does not authenticate their origin as official TinyStories.
    Duplicate held-out stories are assigned together. Any train/held-out exact
    duplicate fails, so it cannot silently leak into either evaluation split.
    """
    for key in ("train_jsonl", "validation_jsonl", "dataset_revision"):
        if not extra.get(key):
            raise ValueError(f"Strict NLP requires extra.{key}; no automatic corpus fallback.")
    if str(extra["dataset_revision"]).startswith("REPLACE_"):
        raise ValueError("Set the exact dataset_revision before running strict NLP.")
    source_hashes = {key: file_sha256(extra[key]) for key in ("train_jsonl", "validation_jsonl")}
    heldout = list(_stories(extra["validation_jsonl"]))
    keys = sorted({key for _, key, _ in heldout})
    if len(keys) < 2:
        raise ValueError("Need at least two distinct held-out stories.")
    rng = np.random.default_rng(int(extra.get("split_seed", 1729)))
    rng.shuffle(keys)
    tuning_keys = set(keys[: len(keys) // 2])
    heldout_keys = set(keys)
    cache_key = hashlib.sha256(
        json.dumps(
            {
                "hashes": source_hashes,
                "split_seed": int(extra.get("split_seed", 1729)),
                "version": 1,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    root = Path(data_root) / "strict_bytes" / cache_key
    root.mkdir(parents=True, exist_ok=True)
    # Validate current sources before publishing any changes to the cache.
    with TemporaryDirectory(dir=root) as temp_dir:
        staging = Path(temp_dir)
        counts, indices = _write_story_splits(
            staging, extra["train_jsonl"], heldout, heldout_keys, tuning_keys
        )
        corpora = {split: root / f"{split}.bin" for split in counts}
        staged_corpora = {split: staging / path.name for split, path in corpora.items()}
        sizes = {split: path.stat().st_size for split, path in staged_corpora.items()}
        for split, size in sizes.items():
            if size == 0:
                raise ValueError(f"Empty {split} corpus.")
        output_hashes = {split: file_sha256(path) for split, path in staged_corpora.items()}
        for split, path in staged_corpora.items():
            _publish_cache_file(path, corpora[split], output_hashes[split])
        manifest = dict(
            source="user-declared TinyStories JSONL export",
            revision=extra["dataset_revision"],
            source_hashes=source_hashes,
            output_hashes=output_hashes,
            story_counts=counts,
            heldout_line_indices=indices,
            split_seed=int(extra.get("split_seed", 1729)),
            duplicate_check="exact stripped-text SHA256; no near-duplicate claim",
            tokenizer="UTF-8 bytes; vocab=256",
            bytes=sizes,
        )
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        _publish_cache_file(manifest_path, root / manifest_path.name, file_sha256(manifest_path))
    arrays = {split: np.memmap(path, mode="r", dtype=np.uint8) for split, path in corpora.items()}
    return arrays, manifest
