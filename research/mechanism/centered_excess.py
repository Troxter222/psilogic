"""Research-only hypothesis: suppress baseline damping; gate on positive excess.

No production API change. Gamma and cap remain .05; no new magnitude tuning.
"""

from __future__ import annotations

import torch

from benchmark.fairbench.research_optimizers import ResearchPsiLogic, research_kwargs
from psilogic._chaos import trust_from_soft_chaos
from research.mechanism.dense_noise import main
from research.mechanism.matched_trust import METHODS, factory


def centered_signal(slow, fast, disagree, *, eps, tau_scale):
    excess = torch.relu(
        2 * torch.sigmoid((fast / (slow + eps) - 1) * (4 / max(tau_scale - 1, 0.25))) - 1
    )
    return torch.tanh(slow) * excess * (0.5 + 0.5 * disagree)


class CenteredExcess(ResearchPsiLogic):
    def __init__(self, params, **kwargs):
        super().__init__(params, variant="full", **kwargs)

    def _apply_decay_and_trust(self, param, raw_grad, state, **kwargs):
        super()._apply_decay_and_trust(param, raw_grad, state, **kwargs)
        if kwargs["disagree"] is None or kwargs["chaos_gain"] <= 0:
            signal = torch.zeros_like(state["soft_chaos"])
        else:
            signal = centered_signal(
                state["slow"],
                state["fast"],
                kwargs["disagree"],
                eps=kwargs["eps"],
                tau_scale=kwargs["tau_scale"],
            )
        applied = trust_from_soft_chaos(
            signal,
            gamma_eff=kwargs["gamma_eff"],
            p_ext=kwargs["p_ext"],
            chaos_gain=kwargs["chaos_gain"],
            max_cancel=kwargs["max_cancel"],
        )
        state["soft_chaos"].copy_(signal)
        state["computed_trust"] = applied.clone()
        state["applied_trust"] = applied.clone()
        state["research_cap_hit"] = (
            (1 - applied) >= min(kwargs["max_cancel"], 0.99) - 1e-7
        ).float()
        return applied


def build_candidate(name, params, **kwargs):
    if name == "psilogic_centered_excess":
        return CenteredExcess(
            params,
            lr=kwargs["lr"],
            weight_decay=kwargs["weight_decay"],
            **research_kwargs(kwargs["detector_warmup"]),
        )
    return factory(name, params, **kwargs)


if __name__ == "__main__":
    main(
        methods=(*METHODS, "psilogic_centered_excess"),
        optimizer_factory=build_candidate,
        reference="psilogic_centered_excess",
        seed_offset=600,
    )
