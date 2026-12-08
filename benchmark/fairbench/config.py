"""Typed configuration objects for the FairBench benchmark.

Dataclasses collect the configured experiment settings for serialization and
logging to CSV or W&B. Resolved runtime details may need separate records.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Canonical names. Using constants avoids silent typos across the codebase.

OPTIMIZERS: tuple[str, ...] = ("adam", "adamw", "lion", "psilogic")
RESEARCH_OPTIMIZERS: tuple[str, ...] = (
    "psilogic_none",
    "psilogic_constant",
    "psilogic_delayed",
    "psilogic_norm_only",
    "psilogic_disagree_only",
    "psilogic_centered",
    "psilogic_spikeguard",
)
ARENAS: tuple[str, ...] = ("nlp", "vit", "resnet", "diffusion")

#: The optimizer treated as the "method under test" for significance testing.
REFERENCE_OPTIMIZER: str = "psilogic"


@dataclass
class SweepConfig:
    """Stage-1 learning-rate sweep settings.

    The sweep runs each optimizer for a short budget and selects the LR that
    minimizes validation loss. Every optimizer uses the same candidate grid
    and sweep budget; this does not equalize all hyperparameter tuning effort.
    """

    #: Log-spaced grid of candidate learning rates (inclusive endpoints).
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    num_lrs: int = 7
    #: Budget for each trial. Whichever limit is hit first stops the trial.
    max_steps: int = 500
    max_epochs: int = 5
    #: If True, an explicit grid overrides the (lr_min, lr_max, num_lrs) range.
    explicit_grid: Optional[list[float]] = None
    seeds: list[int] = field(default_factory=lambda: [3, 4])
    optimizer_grids: dict[str, list[float]] = field(default_factory=dict)

    def grid(self, optimizer: Optional[str] = None) -> list[float]:
        """Return the concrete list of learning rates to evaluate."""
        if optimizer in self.optimizer_grids:
            return sorted(set(self.optimizer_grids[optimizer]))
        if self.explicit_grid:
            return sorted(set(self.explicit_grid))
        # Geometric (log-uniform) spacing -- the standard choice for LR search.
        import numpy as np

        lrs = np.geomspace(self.lr_min, self.lr_max, self.num_lrs)
        return [float(x) for x in lrs]


@dataclass
class TrainConfig:
    """Stage-2 full-training settings, shared across arenas."""

    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    max_steps: int = 2000
    max_epochs: int = 10
    #: Steps between validation passes. ``0`` -> validate once per epoch only.
    eval_every: int = 200
    #: Gradient clipping (global norm). ``0`` disables.
    grad_clip: float = 1.0
    #: Optional linear warmup (in steps) followed by cosine decay to 0.
    warmup_steps: int = 100
    use_scheduler: bool = True


@dataclass
class HardwareConfig:
    """Single-GPU hardware / performance knobs."""

    device: str = "cuda"
    #: Automatic mixed precision via ``torch.amp.autocast``.
    amp: bool = True
    amp_dtype: str = "float16"  # one of {"float16", "bfloat16"}
    #: Pass ``foreach=True`` / ``use_foreach=True`` to optimizers when possible.
    use_foreach: bool = True
    #: ``torch.compile`` the model (PyTorch >= 2.0). Off by default for fairness
    #: and portability; the optimizer is what we benchmark, not the compiler.
    compile_model: bool = False
    num_workers: int = 4
    pin_memory: bool = True
    #: cudnn.benchmark -- safe speed-up for fixed input sizes.
    cudnn_benchmark: bool = True


@dataclass
class ArenaConfig:
    """Per-arena data / model / batching configuration.

    Defaults are intentionally modest so the full benchmark is tractable on a
    single consumer GPU. Override via the CLI or a JSON config for full runs.
    """

    name: str
    batch_size: int = 64
    data_root: str = "./data"
    #: Arena-specific extra options (model width, image size, etc.).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoggingConfig:
    """Where and how results are recorded."""

    output_dir: str = "./results"
    run_name: Optional[str] = None
    csv: bool = True
    tensorboard: bool = True
    wandb: bool = False
    wandb_project: str = "fairbench-optimizers"
    wandb_entity: Optional[str] = None
    #: Make learning-curve plots (PNG) with ±std seed-spread bands.
    plots: bool = True
    #: Log scalars at most every ``log_every`` steps to keep overhead low.
    log_every: int = 10


@dataclass
class BenchmarkConfig:
    """Top-level configuration describing an entire benchmark invocation."""

    arenas: list[str] = field(default_factory=lambda: list(ARENAS))
    optimizers: list[str] = field(default_factory=lambda: list(OPTIMIZERS))
    sweep: SweepConfig = field(default_factory=SweepConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    arena_configs: dict[str, ArenaConfig] = field(default_factory=dict)

    #: Skip Stage 1 and use these LRs directly: ``{arena: {optimizer: lr}}``.
    fixed_lrs: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Synthetic-data mode: tiny generated datasets for CI / smoke tests.
    synthetic: bool = False
    #: Never download; require pre-staged datasets under ``data_root``.
    offline: bool = False
    seed_base: int = 1234
    strict: bool = False
    #: Strict research runs use the same unmodified scalar arithmetic for controls.
    weight_decay: float = 0.0
    constant_trust: float = 0.99
    detector_warmup: int = 500
    #: A tuning-derived threshold; None means no time-to-target analysis.
    target: Optional[float] = None
    #: Pilots inspect tuning metrics only; confirmation explicitly unlocks test.
    evaluate_test: bool = False

    @property
    def seeds(self) -> list[int]:
        return self.train.seeds

    @seeds.setter
    def seeds(self, seeds: list[int]) -> None:
        self.train.seeds = list(seeds)

    def validate(self) -> None:
        if not self.arenas or not self.optimizers:
            raise ValueError("At least one arena and optimizer are required.")
        if len(set(self.seeds)) != len(self.seeds) or not self.seeds:
            raise ValueError("Evaluation seeds must be nonempty and unique.")
        if self.train.max_steps <= 0 or self.train.max_epochs <= 0:
            raise ValueError("Training budgets must be positive.")
        if self.logging.log_every <= 0:
            raise ValueError("log_every must be positive.")
        if set(self.arenas) - set(ARENAS) or set(self.optimizers) - set(
            OPTIMIZERS + RESEARCH_OPTIMIZERS
        ):
            raise ValueError("Unknown arena or optimizer.")
        if self.target is not None and not math.isfinite(self.target):
            raise ValueError("target must be finite.")
        if any(not math.isfinite(lr) or lr <= 0 for lr in self.sweep.grid()):
            raise ValueError("Learning rates must be finite and positive.")
        for grid in self.sweep.optimizer_grids.values():
            if not grid or any(not math.isfinite(lr) or lr <= 0 for lr in grid):
                raise ValueError("Per-optimizer grids must contain finite positive LRs.")
        if self.strict:
            if set(self.arenas) - {"nlp", "vit"}:
                raise ValueError("Strict mode currently supports nlp and vit only.")
            if not self.sweep.seeds or len(set(self.sweep.seeds)) != len(self.sweep.seeds):
                raise ValueError("Tuning seeds must be nonempty and unique.")
            if set(self.sweep.seeds) & set(self.seeds):
                raise ValueError("Tuning and evaluation seeds must be disjoint.")
            if self.hardware.compile_model:
                raise ValueError("Strict mode requires an uncompiled model.")
            if (
                not math.isfinite(self.weight_decay)
                or self.weight_decay < 0
                or not 0 < self.constant_trust <= 1
            ):
                raise ValueError("Require weight_decay >= 0 and 0 < constant_trust <= 1.")
            if self.detector_warmup < 0:
                raise ValueError("Strict mode requires an explicit detector_warmup >= 0.")

    def arena_config(self, arena: str) -> ArenaConfig:
        """Return (creating if needed) the :class:`ArenaConfig` for ``arena``."""
        if arena not in self.arena_configs:
            self.arena_configs[arena] = ArenaConfig(name=arena)
        return self.arena_configs[arena]

    # ----------------------------- (de)serialization -------------------- #

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkConfig:
        """Rebuild a config from a (possibly partial) dictionary."""
        data = dict(data)
        data.pop("runtime_hardware", None)
        legacy_seeds = data.pop("seeds", None)
        sweep = SweepConfig(**data.pop("sweep", {}) or {})
        train = TrainConfig(**data.pop("train", {}) or {})
        if legacy_seeds is not None:
            train.seeds = list(legacy_seeds)
        hardware = HardwareConfig(**data.pop("hardware", {}) or {})
        logging_cfg = LoggingConfig(**data.pop("logging", {}) or {})
        arena_cfgs_raw = data.pop("arena_configs", {}) or {}
        arena_cfgs = {k: ArenaConfig(**v) for k, v in arena_cfgs_raw.items()}
        return cls(
            sweep=sweep,
            train=train,
            hardware=hardware,
            logging=logging_cfg,
            arena_configs=arena_cfgs,
            **data,
        )

    @classmethod
    def from_json(cls, path: str) -> BenchmarkConfig:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
