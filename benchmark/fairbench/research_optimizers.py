"""Scalar, inspectable mechanism controls. These are not public PsiLogic presets."""

from __future__ import annotations

import math
from typing import Any

import torch

from psilogic import PsiLogic
from psilogic._chaos import soft_chaos_signal, trust_from_soft_chaos


class ResearchPsiLogic(PsiLogic):
    """Reuse production moments/detector; change only the applied trust.

    All variants use the scalar backend, FP32 state, no preprocessing, no
    secondary decay and no internal gamma schedule. A delayed signal belongs
    to this trajectory and is stored per tensor, including across checkpoints.
    It does not make the current Adam second moment predictable.
    """

    def __init__(self, params, *, variant="full", constant_trust=0.99, **kwargs):
        if variant not in {"full", "none", "constant", "delayed", "norm_only", "disagree_only"}:
            raise ValueError(f"Unknown trust variant: {variant}")
        if not math.isfinite(constant_trust) or not 0 < constant_trust <= 1:
            raise ValueError("constant_trust must be in (0, 1].")
        kwargs.update(
            use_foreach=False,
            use_fused_cuda=False,
            agc_clip=0.0,
            grad_centralize=False,
            quantum_decay=0.0,
            gamma_auto=False,
            gamma_T_max=0,
            lion_mode=False,
        )
        super().__init__(params, **kwargs)
        # Store control settings in groups so state_dict round trips preserve them.
        for group in self.param_groups:
            group.update(research_variant=variant, constant_trust=constant_trust)
            if variant in {"none", "constant"}:
                group["gamma"] = 0.0

    def _step_scalar(self, group):
        self._active_research_group = group
        super()._step_scalar(group)

    def _apply_decay_and_trust(self, param, raw_grad, state, **kwargs):
        group = self._active_research_group
        variant = group["research_variant"]
        trust = super()._apply_decay_and_trust(param, raw_grad, state, **kwargs)
        current = torch.ones_like(state["soft_chaos"]) if trust is None else trust
        if variant in {"norm_only", "disagree_only"} and trust is not None:
            norm_signal = soft_chaos_signal(
                state["slow"],
                state["fast"],
                torch.zeros_like(current),
                adaptive_tau=kwargs["adaptive_tau"],
                chaos_tau=kwargs["chaos_tau"],
                tau_scale=kwargs["tau_scale"],
                eps=kwargs["eps"],
            )
            signal = norm_signal if variant == "norm_only" else state["soft_chaos"] - norm_signal
            state["soft_chaos"].copy_(signal)
            current = trust_from_soft_chaos(
                signal,
                gamma_eff=kwargs["gamma_eff"],
                p_ext=kwargs["p_ext"],
                chaos_gain=kwargs["chaos_gain"],
                max_cancel=kwargs["max_cancel"],
            )
        if variant == "none":
            applied = torch.ones_like(current)
        elif variant == "constant":
            applied = torch.full_like(current, group["constant_trust"])
        elif variant == "delayed":
            applied = state.get("previous_trust", torch.ones_like(current)).clone()
            state["previous_trust"] = current.detach().clone()
        else:
            applied = current
        state["computed_trust"] = current.detach().clone()
        state["applied_trust"] = applied.detach().clone()
        state["research_cap_hit"] = (
            ((1.0 - applied) >= min(kwargs["max_cancel"], 0.99) - 1e-7).float()
            if variant not in {"none", "constant"}
            else torch.zeros_like(current)
        )
        return applied


def research_kwargs(warmup: int = 500) -> dict[str, Any]:
    return dict(
        betas=(0.9, 0.999),
        eps=1e-8,
        gamma=0.05,
        p_ext=1.0,
        max_cancel=0.05,
        adaptive_tau=True,
        tau_scale=2.0,
        chaos_warmup=warmup,
    )
