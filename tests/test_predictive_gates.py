import copy

import pytest
import torch

from benchmark.fairbench.research_optimizers import research_kwargs
from research.mechanism.predictive_gates import PredictiveGate


@pytest.mark.parametrize("gate", ["innovation", "conflict"])
def test_predictive_scale_and_checkpoint(gate):
    gradients = [torch.tensor([1.0, 2.0])] * 12 + [
        torch.tensor([-3.0, -2.0]),
        torch.tensor([30.0, 20.0]),
        torch.zeros(2),
    ]
    paths = []
    for scale in (1.0, 100.0):
        p = torch.nn.Parameter(torch.ones(2))
        opt = PredictiveGate([p], gate=gate, lr=0.01, weight_decay=0, **research_kwargs(0))
        trusts = []
        for i, grad in enumerate(gradients):
            p.grad = grad * scale
            opt.step()
            trust = float(opt.state[p]["applied_trust"])
            assert 0.95 - 1e-6 <= trust <= 1.0
            trusts.append(trust)
            if i == 12:
                saved = copy.deepcopy(opt.state_dict())
                q = torch.nn.Parameter(p.detach().clone())
                restored = PredictiveGate([q], gate=gate, lr=0.3, **research_kwargs(9))
                restored.load_state_dict(saved)
            elif i > 12:
                q.grad = grad * scale
                restored.step()
                torch.testing.assert_close(q, p, rtol=0, atol=0)
        paths.append(trusts)
    torch.testing.assert_close(torch.tensor(paths[0]), torch.tensor(paths[1]))
    if gate == "conflict":
        assert paths[0][12] < 0.96  # Momentum has not yet followed the reversal.
    else:
        assert paths[0][13] < 0.96  # Abrupt error increase, relative to its history.


@pytest.mark.parametrize("gate", ["innovation", "conflict"])
def test_constant_gradient_and_warmup(gate):
    p = torch.nn.Parameter(torch.ones(2))
    opt = PredictiveGate([p], gate=gate, lr=0.01, weight_decay=0, **research_kwargs(4))
    for _ in range(20):
        p.grad = torch.ones_like(p)
        opt.step()
        assert float(opt.state[p]["applied_trust"]) == 1.0
