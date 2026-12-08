"""Scalar, inspectable mechanism controls. These are not public PsiLogic presets."""

from __future__ import annotations

import math
from typing import Any

import torch

from psilogic import PsiLogic
from psilogic._chaos import soft_chaos_signal, trust_from_soft_chaos
from psilogic.optimizer import _init_param_state

VARIANTS = frozenset(
    {"full", "none", "constant", "delayed", "norm_only", "disagree_only", "centered", "spikeguard"}
)

# ``centered``: two-sided trust from the detector signal's deviation from its
# own running mean. Mean trust stays near 1, so a benefit cannot come from a
# smaller effective LR, only from when the signal moves. Fixed a priori.
CENTER_BETA = 0.98  # EMA of the signal mean/variance, about 50 steps
CENTER_GAIN = 0.05  # trust change per standard deviation of the signal
CENTER_CAP = 0.10  # trust stays in [0.9, 1.1]
CENTER_SD_FLOOR = 1e-3

# ``spikeguard``: no trust damping. A tensor's gradient whose norm exceeds
# SPIKE_TAU times its own running norm is rescaled before it enters m and v.
SPIKE_TAU = 3.0
SPIKE_BETA = 0.99
SPIKE_WARMUP = 100  # per-tensor steps before clipping may start


class ResearchPsiLogic(PsiLogic):
    """Reuse production moments/detector; change only the applied trust.

    All variants use the scalar backend, FP32 state, no preprocessing, no
    secondary decay and no internal gamma schedule. A delayed signal belongs
    to this trajectory and is stored per tensor, including across checkpoints.
    It does not make the current Adam second moment predictable.
    """

    def __init__(self, params, *, variant="full", constant_trust=0.99, **kwargs):
        if variant not in VARIANTS:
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
            if variant in {"none", "constant", "spikeguard"}:
                group["gamma"] = 0.0

    def _step_scalar(self, group):
        self._active_research_group = group
        if group["research_variant"] == "spikeguard":
            self._guard_spikes(group)
        super()._step_scalar(group)

    def _guard_spikes(self, group):
        """Rescale per-tensor gradient spikes relative to the tensor's own norm history."""
        for param in group["params"]:
            if param.grad is None:
                continue
            state = self.state[param]
            if not state:
                _init_param_state(state, param)
            norm = param.grad.detach().float().norm()
            ema = state.get("spike_norm_ema")
            if ema is None:
                state["spike_norm_ema"] = norm.reshape(1).clone()
                state["spike_clipped"] = torch.zeros(1, device=param.device)
                continue
            limit = SPIKE_TAU * ema
            clipped = (
                (norm > limit).float()
                if state["t"] >= SPIKE_WARMUP
                else torch.zeros(1, device=param.device)
            )
            scale = torch.where(clipped > 0, limit / (norm + 1e-12), torch.ones_like(limit))
            param.grad.mul_(scale.to(param.grad.dtype))
            ema.mul_(SPIKE_BETA).add_(torch.minimum(norm, limit), alpha=1 - SPIKE_BETA)
            state["spike_clipped"] = clipped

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
        if variant in {"none", "spikeguard"}:
            applied = torch.ones_like(current)
        elif variant == "centered":
            applied = self._centered_trust(state, trust)
        elif variant == "constant":
            applied = torch.full_like(current, group["constant_trust"])
        elif variant == "delayed":
            applied = state.get("previous_trust", torch.ones_like(current)).clone()
            state["previous_trust"] = current.detach().clone()
        else:
            applied = current
        state["computed_trust"] = current.detach().clone()
        state["applied_trust"] = applied.detach().clone()
        if variant == "spikeguard":
            # Reused diagnostic column: fraction of tensors clipped this step.
            state["research_cap_hit"] = state.get(
                "spike_clipped", torch.zeros_like(current)
            ).clone()
        elif variant == "centered":
            state["research_cap_hit"] = ((applied - 1.0).abs() >= CENTER_CAP - 1e-7).float()
        else:
            state["research_cap_hit"] = (
                ((1.0 - applied) >= min(kwargs["max_cancel"], 0.99) - 1e-7).float()
                if variant not in {"none", "constant"}
                else torch.zeros_like(current)
            )
        return applied

    @staticmethod
    def _centered_trust(state, trust):
        """Two-sided trust from the z-score of the detector signal against its own past."""
        if trust is None:  # detector still in warmup
            return torch.ones_like(state["soft_chaos"])
        signal = state["soft_chaos"]
        if "center_mean" not in state:
            state["center_mean"] = signal.detach().clone()
            state["center_var"] = torch.zeros_like(signal)
            return torch.ones_like(signal)
        mean, var = state["center_mean"], state["center_var"]
        z = (signal - mean) / (var.sqrt() + CENTER_SD_FLOOR)
        delta = signal - mean
        mean.add_(delta, alpha=1 - CENTER_BETA)
        var.mul_(CENTER_BETA).addcmul_(delta, delta, value=CENTER_BETA * (1 - CENTER_BETA))
        return (1.0 - CENTER_GAIN * z).clamp(1.0 - CENTER_CAP, 1.0 + CENTER_CAP)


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
