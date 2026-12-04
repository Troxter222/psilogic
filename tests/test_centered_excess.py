import pytest
import torch

from benchmark.fairbench.research_optimizers import research_kwargs
from research.mechanism.centered_excess import CenteredExcess, centered_signal


def test_no_baseline_damping_and_positive_spike_response():
    slow = torch.ones(1)
    for disagreement in (0.0, 0.5, 1.0):
        assert (
            centered_signal(slow, slow, torch.tensor([disagreement]), eps=1e-8, tau_scale=2).item()
            == 0
        )
    p = torch.nn.Parameter(torch.ones(2))
    opt = CenteredExcess([p], lr=0.01, weight_decay=0, **research_kwargs(4))
    for _ in range(10):
        p.grad = torch.ones_like(p)
        opt.step()
        assert float(opt.state[p]["applied_trust"]) == 1.0
    p.grad = torch.full_like(p, 30.0)
    opt.step()
    assert 0.95 <= float(opt.state[p]["applied_trust"]) < 1.0
    state = opt.state_dict()
    other = CenteredExcess([p], lr=0.1, **research_kwargs(0))
    other.load_state_dict(state)
    assert other.param_groups[0]["chaos_warmup"] == 4
    assert torch.equal(other.state[p]["applied_trust"], opt.state[p]["applied_trust"])
