"""Read actual detector state and applied trust; never fabricate an inactive signal."""

from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer

from psilogic._chaos import auto_gamma, effective_gamma_and_qd, effective_warmup

from .optimizers import is_psilogic


def psilogic_chaos_metrics(optimizer: Optimizer) -> dict[str, float]:
    """Tensor-weighted statistics; trust comes from the actual control if present.

    With inactive cancellation, stored soft_chaos=0 and trust=1 are preserved.
    Reading CUDA scalars synchronizes, so callers must throttle this diagnostic.
    """
    if not is_psilogic(optimizer):
        return {}
    fasts, slows, ratios, signals, trusts, caps = [], [], [], [], [], []
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state or "fast" not in state:
                continue
            fast, slow = float(state["fast"]), float(state["slow"])
            soft = float(state["soft_chaos"])
            step = int(state["t"])
            gamma, _ = effective_gamma_and_qd(step, group["gamma_T_max"], group["gamma"], 0.0)
            if group["gamma_auto"]:
                gamma = auto_gamma(slow, step, gamma)
            gain = effective_warmup(step, group["gamma_T_max"], group["chaos_warmup"])
            cancel = min(soft * gamma * group["p_ext"] * gain, min(group["max_cancel"], 0.99))
            trust = float(state["applied_trust"]) if "applied_trust" in state else 1.0 - cancel
            cap = (
                float(state["research_cap_hit"])
                if "research_cap_hit" in state
                else float(cancel > 0 and cancel >= min(group["max_cancel"], 0.99) - 1e-7)
            )
            fasts.append(fast)
            slows.append(slow)
            ratios.append(fast / (slow + group["eps"]))
            signals.append(soft)
            trusts.append(trust)
            caps.append(cap)
    if not fasts:
        return {}

    def mean(values):
        return sum(values) / len(values)

    quantiles = torch.tensor(trusts).quantile(torch.tensor([0.1, 0.5, 0.9])).tolist()
    return {
        "psi/fast_t": mean(fasts),
        "psi/slow_t": mean(slows),
        "psi/ratio_t": mean(ratios),
        "psi/chaos_t": mean(signals),
        "psi/soft_chaos": mean(signals),
        "psi/fast_minus_slow": mean(fasts) - mean(slows),
        "psi/spike_rate": mean([float(r > 1) for r in ratios]),
        "psi/trust_mean": mean(trusts),
        "psi/trust_min": min(trusts),
        "psi/trust_max": max(trusts),
        "psi/trust_p10": quantiles[0],
        "psi/trust_p50": quantiles[1],
        "psi/trust_p90": quantiles[2],
        "psi/cap_rate": mean(caps),
    }
