"""Research hypotheses only; unchanged Adam moments, no oracle or extra backward.

Innovation uses a lagged baseline of gradient prediction error. Conflict uses
the actual preconditioned Adam direction, rather than raw momentum alignment.
Both retain the original .05 cancellation cap and warmup.
"""

from __future__ import annotations

import torch

from benchmark.fairbench.research_optimizers import ResearchPsiLogic, research_kwargs
from psilogic._chaos import trust_from_soft_chaos
from research.mechanism.matched_trust import ScheduledConstantTrust, factory


class PredictiveGate(ResearchPsiLogic):
    def __init__(self, params, *, gate, **kwargs):
        if gate not in {"innovation", "conflict"}:
            raise ValueError("Unknown predictive gate")
        super().__init__(params, variant="full", **kwargs)
        for group in self.param_groups:
            group["predictive_gate"] = gate

    def _apply_decay_and_trust(self, param, raw_grad, state, **kwargs):
        super()._apply_decay_and_trust(param, raw_grad, state, **kwargs)
        group = self._active_research_group
        eps = kwargs["eps"]
        if group["predictive_gate"] == "innovation":
            beta1 = group["betas"][0]
            # Moments were just updated by the inherited scalar backend.
            # Recover the previous unbiased predictor without a full-size buffer.
            if state["t"] > 1 and beta1 > 0:
                prediction = (state["m"] - (1 - beta1) * raw_grad) / (
                    beta1 * (1 - beta1 ** (state["t"] - 1))
                )
            else:
                prediction = torch.zeros_like(raw_grad)
            error = (raw_grad - prediction).square().mean().reshape(1)
            baseline = state.get("prediction_error_ema", error)
            signal = torch.relu(error - baseline) / (error + baseline + eps**2)
            state["prediction_error_ema"] = (0.95 * baseline + 0.05 * error).detach()
        else:
            direction = state["m"] / (state["v"].sqrt() + eps)
            cosine = (raw_grad * direction).sum() / (raw_grad.norm() * direction.norm() + eps**2)
            signal = (-cosine).clamp(0, 1).reshape(1)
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
        state["research_cap_hit"] = ((1 - applied) >= kwargs["max_cancel"] - 1e-7).float()
        return applied


def build_predictive(name, params, **kwargs):
    common = dict(
        lr=kwargs["lr"],
        weight_decay=kwargs["weight_decay"],
        **research_kwargs(kwargs["detector_warmup"]),
    )
    if name in {"psilogic_innovation", "psilogic_conflict"}:
        return PredictiveGate(params, gate=name.removeprefix("psilogic_"), **common)
    if name == "psilogic_scheduled95":
        return ScheduledConstantTrust(params, constant_trust=0.95, **common)
    return factory(name, params, **kwargs)
