"""Scientific controls: arithmetic, timing of signals, splits and test isolation."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from benchmark.fairbench.cli import build_parser, config_from_args
from benchmark.fairbench.config import BenchmarkConfig
from benchmark.fairbench.probe import psilogic_chaos_metrics
from benchmark.fairbench.research_optimizers import ResearchPsiLogic, research_kwargs
from benchmark.fairbench.strict_data import ByteWindows, prepare_story_splits, stratified_split
from psilogic import PsiLogic


def make_control(variant, **overrides):
    param = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    kwargs = research_kwargs(0)
    kwargs.update(overrides)
    return param, ResearchPsiLogic([param], variant=variant, lr=0.03, weight_decay=0, **kwargs)


def test_full_control_matches_production_moments_and_updates():
    param, control = make_control("full")
    other = torch.nn.Parameter(param.detach().clone())
    production = PsiLogic(
        [other],
        lr=0.03,
        weight_decay=0,
        use_foreach=False,
        use_fused_cuda=False,
        **research_kwargs(0),
    )
    for gradient in ([1.0, -1.0], [-4.0, 3.0], [0.01, 0.02], [2.0, -0.5]):
        param.grad = torch.tensor(gradient)
        other.grad = param.grad.clone()
        control.step()
        production.step()
        torch.testing.assert_close(param, other, rtol=0, atol=0)
        for key in ("m", "v", "fast", "slow", "gn_avg", "soft_chaos"):
            torch.testing.assert_close(
                control.state[param][key], production.state[other][key], rtol=0, atol=0
            )


def test_none_is_gamma_zero_and_constant_is_exact_lr_scaling():
    p, none = make_control("none")
    q, constant = make_control("constant")
    r = torch.nn.Parameter(p.detach().clone())
    scaled = PsiLogic(
        [r], lr=0.03 * 0.99, weight_decay=0, gamma=0, use_foreach=False, use_fused_cuda=False
    )
    for gradient in ([1.0, -1.0], [-3.0, 5.0], [0.0, 0.1]):
        for param in (p, q, r):
            param.grad = torch.tensor(gradient)
        none.step()
        constant.step()
        scaled.step()
        torch.testing.assert_close(q, r)
        assert float(none.state[p]["applied_trust"]) == 1
        assert float(none.state[p]["soft_chaos"]) == 0
    assert none.param_groups[0]["gamma"] == 0


def test_delayed_trust_uses_previous_active_tensor_step_and_survives_reload():
    param, optimizer = make_control("delayed", chaos_warmup=1)
    previous = 1.0
    for step in range(5):
        param.grad = torch.tensor([(-1.0) ** step, 2.0])
        optimizer.step()
        state = optimizer.state[param]
        assert float(state["applied_trust"]) == pytest.approx(previous)
        previous = float(state["computed_trust"])
        if step == 2:
            saved = copy.deepcopy(optimizer.state_dict())
            replacement = ResearchPsiLogic([param], variant="none", lr=0.1)
            replacement.load_state_dict(saved)
            optimizer = replacement
            before = int(optimizer.state[param]["t"])
            param.grad = None
            optimizer.step()
            assert optimizer.state[param]["t"] == before


def test_signal_ablations_keep_half_weights():
    params_opts = [make_control(v) for v in ("full", "norm_only", "disagree_only")]
    for p, opt in params_opts:
        p.grad = torch.tensor([1.0, -2.0])
        opt.step()
    # On the first step, all three variants have exactly the same pre-update state.
    full, norm, disagreement = [opt.state[p]["soft_chaos"] for p, opt in params_opts]
    torch.testing.assert_close(full, norm + disagreement)
    assert float(norm) > 0 and float(disagreement) == 0


def test_inactive_probe_does_not_invent_chaos():
    p, opt = make_control("full", chaos_warmup=100)
    p.grad = torch.ones_like(p)
    opt.step()
    metrics = psilogic_chaos_metrics(opt)
    assert metrics["psi/chaos_t"] == 0
    assert metrics["psi/trust_mean"] == 1


def test_full_corpus_train_starts_and_fixed_evaluation_windows():
    data = np.arange(1000, dtype=np.int64)
    train = ByteWindows(data, 8, length=20)
    torch.manual_seed(0)
    starts = [int(train[i][0][0]) for i in range(20)]
    assert max(starts) > 800  # A virtual epoch must not restrict starts to [0, 20).
    eval_ds = ByteWindows(data, 8)
    assert len(eval_ds) == 124
    assert int(eval_ds[1][0][0]) == 8
    assert torch.equal(eval_ds[2][0], eval_ds[2][0])
    with pytest.raises(ValueError, match="short"):
        ByteWindows(np.arange(8), 8)


def test_cifar_split_disjoint_stratified_and_fixed():
    targets = np.repeat(np.arange(100), 500)
    train, tuning = stratified_split(targets)
    assert len(train) == 45000 and len(tuning) == 5000
    assert not set(train) & set(tuning)
    assert set(train) | set(tuning) == set(range(50000))
    assert (train, tuning) == stratified_split(targets)


def story_sources(tmp_path):
    train, val = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    train.write_text(json.dumps({"text": "training story " * 10}) + "\n")
    val.write_text("\n".join(json.dumps({"text": f"heldout {i} " * 10}) for i in range(4)) + "\n")
    return {
        "train_jsonl": str(train),
        "validation_jsonl": str(val),
        "dataset_revision": "fixture-only",
    }


def test_story_splits_whole_stories_and_reject_leakage(tmp_path):
    extra = story_sources(tmp_path)
    cache = tmp_path / "cache"
    arrays, manifest = prepare_story_splits(extra, cache)
    assert set(arrays) == {"train", "tuning", "test"}
    assert not set(manifest["heldout_line_indices"]["tuning"]) & set(
        manifest["heldout_line_indices"]["test"]
    )
    cache_mtimes = {path: path.stat().st_mtime_ns for path in cache.rglob("*.bin")}
    assert len(cache_mtimes) == len(arrays)
    repeated, again = prepare_story_splits(extra, cache)
    assert manifest == again
    assert {path: path.stat().st_mtime_ns for path in cache_mtimes} == cache_mtimes
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], repeated[key])
    with open(extra["train_jsonl"], "a") as stream:
        stream.write(json.dumps({"text": "heldout 0 " * 10}) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        prepare_story_splits(extra, cache)


def test_json_cli_only_explicit_flags_override_and_roundtrip(tmp_path):
    cfg = BenchmarkConfig(arenas=["nlp"], optimizers=["psilogic_none"], strict=True)
    cfg.train.seeds = [100, 101]
    cfg.train.max_steps = 12345
    cfg.hardware.device = "cpu"
    cfg.arena_config("nlp").batch_size = 7
    path = tmp_path / "config.json"
    payload = cfg.to_dict()
    payload["runtime_hardware"] = {"device": "cpu"}
    path.write_text(json.dumps(payload))
    args = build_parser().parse_args(["--config", str(path), "--max-steps", "2000"])
    actual = config_from_args(args)
    assert actual.strict and actual.arenas == ["nlp"]
    assert actual.optimizers == ["psilogic_none"] and actual.seeds == [100, 101]
    assert actual.train.max_steps == 2000  # Explicit flag equals the old parser default.
    assert actual.arena_config("nlp").batch_size == 7
    assert actual.hardware.device == "cpu"
    assert BenchmarkConfig.from_dict(actual.to_dict()).to_dict() == actual.to_dict()


def test_strict_rejects_overlapping_seeds():
    cfg = BenchmarkConfig(arenas=["nlp"], strict=True)
    cfg.train.seeds = [3, 100]
    with pytest.raises(ValueError, match="disjoint"):
        cfg.validate()


def test_strict_engine_never_evaluates_test_during_tuning(tmp_path):
    from torch.utils.data import TensorDataset

    from benchmark.fairbench.arenas.base import Arena
    from benchmark.fairbench.runner import TrainEngine

    class TinyArena(Arena):
        name = "nlp"
        primary_metric = "val_loss"

        def _prepare(self):
            pass

        def build_dataloaders(self):
            raise NotImplementedError

        def build_model(self):
            return torch.nn.Linear(2, 1)

        def forward_loss(self, model, batch, device):
            x, y = batch
            return (model(x) - y).square().mean(), len(x)

        def evaluate(self, model, loader, device, amp_ctx, max_batches=None):
            visited.append(loader.dataset)
            return {"val_loss": 0.5}

    cfg = BenchmarkConfig(arenas=["nlp"], strict=True, detector_warmup=0, evaluate_test=True)
    cfg.hardware.device, cfg.hardware.amp, cfg.hardware.num_workers = "cpu", False, 0
    cfg.hardware.pin_memory = False
    cfg.logging.output_dir = str(tmp_path)
    cfg.train.warmup_steps = 0
    arena = TinyArena(batch_size=2, synthetic=True, extra={"strict": True})
    train = TensorDataset(torch.ones(4, 2), torch.ones(4, 1))
    tuning = TensorDataset(torch.ones(2, 2), torch.ones(2, 1))
    test = TensorDataset(torch.zeros(2, 2), torch.zeros(2, 1))
    arena.test_dataset = test
    engine = TrainEngine(arena, cfg, torch.device("cpu"), train, tuning)
    visited = []
    initial = copy.deepcopy(arena.build_model().state_dict())
    result = engine.run("psilogic", 0.01, 3, initial, 2, 1, 0, phase="tuning")
    assert not result.failed and visited == [tuning]
    visited.clear()
    result = engine.run("psilogic", 0.01, 100, initial, 2, 1, 0)
    assert visited == [tuning, test] and "test_loss" in result.final_metrics
    assert result.resolved["completed_steps"] == 2
    assert result.resolved["optimizer_config"]["backend"] == "scalar"
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2
    cfg.evaluate_test = False
    visited.clear()
    engine.run("psilogic", 0.01, 101, initial, 2, 1, 0)
    assert visited == [tuning]


def test_strict_oom_does_not_change_batch_size(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from benchmark.fairbench.runner import BenchmarkRunner

    cfg = BenchmarkConfig(arenas=["nlp"], strict=True)
    cfg.hardware.device = "cpu"
    cfg.logging.output_dir = str(tmp_path / "oom")
    cfg.logging.tensorboard = False
    runner = BenchmarkRunner(cfg)
    arena = SimpleNamespace(name="nlp", batch_size=64)

    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("fixture OOM")

    engine = SimpleNamespace(run=fail)
    result = runner._run_with_oom_retry(engine, arena, "psilogic", 0.001, 100, {})
    assert result.failed and arena.batch_size == 64
    assert "batch unchanged" in result.error


def test_strict_model_cannot_fallback(monkeypatch):
    from benchmark.fairbench.arenas.vit import ViTArena

    arena = ViTArena(extra={"strict": True, "architecture": "unknown:model"})
    with pytest.raises(ValueError, match="Unsupported strict architecture"):
        arena.build_model()


def test_strict_rejects_existing_output_directory(tmp_path):
    from benchmark.fairbench.runner import BenchmarkRunner

    cfg = BenchmarkConfig(arenas=["nlp"], strict=True)
    cfg.hardware.device = "cpu"
    cfg.logging.output_dir = str(tmp_path)
    (tmp_path / "summary.csv").write_text("precious existing result")
    with pytest.raises(ValueError, match="empty output"):
        BenchmarkRunner(cfg)
    assert (tmp_path / "summary.csv").read_text() == "precious existing result"


def test_cpu_metrics_do_not_touch_available_cuda(monkeypatch):
    from benchmark.fairbench.metrics import StepTimer, peak_vram_mb, reset_peak_vram

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def unexpected(*args, **kwargs):
        raise AssertionError("CPU measurements must not call CUDA profiling")

    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, unexpected)
    cpu = torch.device("cpu")
    reset_peak_vram(cpu)
    assert peak_vram_mb(cpu) == 0
    with StepTimer(cpu) as timer:
        pass
    assert timer.elapsed >= 0


def test_strict_native_adamw_forces_single_tensor_backend():
    from benchmark.fairbench.optimizers import build_optimizer

    param = torch.nn.Parameter(torch.ones(2))
    optimizer = build_optimizer("adamw", [param], lr=0.001, strict=True, use_foreach=True)
    assert optimizer.param_groups[0]["foreach"] is False


def test_centered_trust_is_two_sided_and_near_one_on_average():
    param, optimizer = make_control("centered", chaos_warmup=1)
    torch.manual_seed(0)
    trusts = []
    for _ in range(300):
        param.grad = torch.randn(2)
        optimizer.step()
        trusts.append(float(optimizer.state[param]["applied_trust"]))
    late = trusts[50:]
    assert min(late) < 1 < max(late)
    assert all(0.9 - 1e-6 <= t <= 1.1 + 1e-6 for t in trusts)
    assert sum(late) / len(late) == pytest.approx(1.0, abs=0.02)


def test_spikeguard_clips_a_spike_before_the_moments_and_never_damps():
    from benchmark.fairbench.research_optimizers import SPIKE_TAU, SPIKE_WARMUP

    param, optimizer = make_control("spikeguard")
    for _ in range(SPIKE_WARMUP + 5):
        param.grad = torch.tensor([1.0, -1.0])
        optimizer.step()
        assert float(optimizer.state[param]["applied_trust"]) == 1
    state = optimizer.state[param]
    m_before = state["m"].clone()
    param.grad = torch.tensor([100.0, -100.0])
    optimizer.step()
    assert float(state["research_cap_hit"]) == 1
    clipped_grad = torch.tensor([1.0, -1.0]) * SPIKE_TAU
    torch.testing.assert_close(
        state["m"], 0.9 * m_before + 0.1 * clipped_grad, rtol=1e-4, atol=1e-5
    )
    assert optimizer.param_groups[0]["gamma"] == 0
