"""Check the scheduled control against independent explicit step scaling."""

import copy

import pytest
import torch

from benchmark.fairbench.research_optimizers import ResearchPsiLogic, research_kwargs
from research.mechanism.matched_trust import ScheduledConstantTrust


def test_scheduled_control_matches_manual_lr_and_resumes():
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    q = torch.nn.Parameter(p.detach().clone())
    control = ScheduledConstantTrust([p], lr=0.03, weight_decay=0, **research_kwargs(4))
    reference = ResearchPsiLogic([q], variant="none", lr=0.03, weight_decay=0, **research_kwargs(4))
    for step in range(1, 10):
        expected = 1.0 if step <= 4 else 0.98
        gradient = torch.tensor([(-1.0) ** step, 0.1 * step])
        p.grad = gradient.clone()
        q.grad = gradient.clone()
        reference.param_groups[0]["lr"] = 0.03 * expected
        control.step()
        reference.step()
        torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-7)
        assert float(control.state[p]["applied_trust"]) == pytest.approx(expected)
        if step == 6:
            saved = copy.deepcopy(control.state_dict())
            control = ScheduledConstantTrust([p], lr=0.1, constant_trust=0.5, **research_kwargs(0))
            control.load_state_dict(saved)
            assert control.param_groups[0]["constant_trust"] == 0.98
    previous = copy.deepcopy(control.state[p])
    p.grad = None
    control.step()
    assert control.state[p]["t"] == previous["t"]


def test_scheduled_control_ramp():
    p = torch.nn.Parameter(torch.tensor([1.0]))
    opt = ScheduledConstantTrust([p], lr=0.01, **research_kwargs(8))
    for step in range(1, 12):
        p.grad = torch.ones_like(p)
        opt.step()
        expected = 1.0 if step <= 8 else (0.99 if step == 9 else 0.98)
        assert float(opt.state[p]["applied_trust"]) == pytest.approx(expected)


def test_variance_window_preserves_original_and_rejects_invalid():
    from research.mechanism.run import trajectory

    original, rows = trajectory("variance_switch", "adamw", 0.03, 7, 12, 2, True)
    explicit, other = trajectory(
        "variance_switch", "adamw", 0.03, 7, 12, 2, True, variance_window=(4, 8, 8.0)
    )
    assert original == explicit and rows == other
    changed, _ = trajectory("variance_switch", "adamw", 0.03, 7, 12, 2, variance_window=(2, 9, 4.0))
    assert changed["score"] != original["score"]
    with pytest.raises(ValueError):
        trajectory("variance_switch", "adamw", 0.03, 7, 12, 2, variance_window=(8, 4, 8.0))
    with pytest.raises(ValueError):
        trajectory("stationary_noise", "adamw", 0.03, 7, 12, 2, variance_window=(4, 8, 8.0))


def test_offline_labels_do_not_change_training_and_oracle_beats_endpoints():
    from research.mechanism.run import trajectory

    kwargs = {
        "scenario": "variance_switch",
        "method": "psilogic",
        "lr": 0.03,
        "seed": 17,
        "steps": 20,
        "warmup": 4,
    }
    plain, _ = trajectory(**kwargs)
    logged, rows = trajectory(**kwargs, record=True)
    assert plain == logged
    for row in rows:
        assert 0.95 <= row["oracle_uniform_trust"] <= 1.0
        endpoint95 = row["matched_base_loss"] - row["matched_uniform95_benefit"]
        assert row["oracle_uniform_loss"] <= min(row["matched_base_loss"], endpoint95) + 1e-6
        assert row["matched_vs_scheduled98_benefit"] == pytest.approx(
            row["matched_scheduled98_loss"] - row["loss"]
        )
