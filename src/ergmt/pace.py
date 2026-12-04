"""Extreme-RGMT §V-A, Algorithm 1 and Eqs. 14–19."""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn


class Pace:
    def __init__(self, actor: nn.Module, state: dict | None = None, *, weight: float | None = None):
        # Keep the base policy and its normalizers independent of live and EMA updates.
        self.reference = copy.deepcopy(actor).eval().requires_grad_(False)
        self.rho = next(actor.parameters()).new_tensor(0.6, dtype=torch.float32)
        self.loss = torch.zeros_like(self.rho)
        self.fixed_weight = None if weight is None else self.rho.new_tensor(weight)
        if state is not None:
            self.reference.load_state_dict(state["reference"])
            self.rho.copy_(state["rho"])

    def state_dict(self) -> dict:
        return {"reference": self.reference.state_dict(), "rho": self.rho}

    @torch.no_grad()
    def update_ratio(self, valid: Tensor, n_acq: int) -> None:
        """§V-A.3. Count valid windows before any resampling, by physical environment."""
        total = valid.sum()
        observed = valid[..., :n_acq].sum() / total.clamp_min(1)
        self.rho.copy_(torch.where(total > 0, 0.99 * self.rho + 0.01 * observed, self.rho))

    @property
    def weight(self) -> Tensor:
        if self.fixed_weight is not None:
            return self.fixed_weight
        return (0.3 + 5.0 * (self.rho - 0.6).clamp_min(0)).clamp_max(1.0)

    def penalty(self, actor: nn.Module, history: Tensor, goals: Tensor) -> Tensor:
        """Eq. 15 sums over action dimensions, then averages over consolidation states."""
        with torch.no_grad():
            target = self.reference(history, goals)
        error = actor(history, goals).float() - target.float()
        mse = error.square().sum(-1).mean()
        self.loss.copy_(mse.detach())
        return self.weight * mse
