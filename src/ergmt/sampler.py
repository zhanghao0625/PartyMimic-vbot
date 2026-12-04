"""Extreme-RGMT §IV-B.3, §V-A.1: fixed environment roles and reset distributions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from partymimic.motion import MotionLib


# Eq. 13 leaves both constants unspecified. PartyMimic records failures as rates in [0, 1].
FAILURE_CAP = 1.0
UNIFORM_BASELINE = 0.1


class RoleSampler:
    """Assign the first n_acq environments to acquisition, including after partial resets.

    Without stratification, both roles see the full library. Without PACE, only
    acquisition environments are present. Clip ends in MotionLib are inclusive.
    """

    def __init__(self, motion: MotionLib, challenging: torch.Tensor | None, num_envs: int,
                 pace: bool, fraction: float = 0.8, *, mastered: torch.Tensor | None = None):
        if num_envs < 1 or (pace and (num_envs < 2 or not 0 < fraction < 1)):
            raise ValueError("PACE requires at least two environments and 0 < fraction < 1")
        self.n_acq = min(num_envs - 1, max(1, round(num_envs * fraction))) if pace else num_envs
        self.motion = motion
        usable = motion.clip_start < motion.clip_end  # a reset needs at least one transition
        if challenging is None:
            self.acquisition = usable
            mastered = usable
        else:
            if challenging.shape != usable.shape or challenging.dtype != torch.bool:
                raise ValueError("challenging must contain one boolean per motion clip")
            challenging = challenging.to(usable.device)
            self.acquisition = usable & challenging
            # Unselected challenging clips must not leak into consolidation.
            if mastered is None:
                mastered = ~challenging
            elif mastered.shape != usable.shape or mastered.dtype != torch.bool:
                raise ValueError("mastered must contain one boolean per motion clip")
            mastered = usable & mastered.to(usable.device)
            if (self.acquisition & mastered).any():
                raise ValueError("acquisition and mastered clips overlap")

        self.mastered = mastered.nonzero(as_tuple=True)[0] if pace else None
        if pace and self.mastered.numel() == 0:
            raise ValueError("PACE requires at least one mastered clip with a valid transition")

        # Exclude a final bin containing only the clip's terminal frame. Sampling
        # it and clamping to the previous bin would corrupt reset statistics.
        clip_end = motion.clip_end[motion.bin_clip]
        next_start = torch.cat((motion.bin_start[1:], clip_end[-1:]))
        self.bin_end = torch.minimum(next_start, clip_end)  # exclusive for reset frames
        self.active = self.acquisition[motion.bin_clip] & (motion.bin_start < self.bin_end)
        self.num_bins = int(self.active.sum().item())
        if self.num_bins == 0:
            raise ValueError("acquisition requires at least one clip with a valid transition")

    def exits(self, frames: torch.Tensor, done: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Eq. 12: count a failure or a successful exit once per visited bin."""
        frames = frames[:self.n_acq]
        bins = self.motion.frame_bin[frames]
        crossed = self.motion.frame_bin[frames + 1] != bins
        return bins, (crossed | done[:self.n_acq].bool()).float()

    def difficulty(self, bin_fail: torch.Tensor) -> torch.Tensor:
        """Eqs. 12–13, 20: return B * p for every bin, zero outside acquisition.

        TrackingSim maintains the failure EMA. Zero total failures give a uniform reset.
        The returned weights can also be used directly by torch.multinomial.
        """
        scores = bin_fail.clamp(0, FAILURE_CAP).masked_fill(~self.active, 0)
        total = scores.sum()
        relative = scores * self.num_bins / torch.where(total > 0, total, 1.0)
        mixed = (relative + UNIFORM_BASELINE) / (1.0 + UNIFORM_BASELINE)
        return torch.where(total > 0, mixed, 1.0).masked_fill(~self.active, 0)

    def sample(self, env_ids: torch.Tensor, bin_fail: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """§V-A.1: adaptive acquisition bins, uniform consolidation clips then frames."""
        n = env_ids.numel()
        if n == 0:
            return env_ids.clone(), env_ids.clone()
        m = self.motion
        bins = torch.multinomial(self.difficulty(bin_fail), n, replacement=True)
        start, end = m.bin_start[bins], self.bin_end[bins]
        if self.mastered is not None:
            # Fixed shapes for CUDA Graph replay, even when only some environments reset.
            clips = self.mastered[torch.randint(self.mastered.numel(), (n,), device=env_ids.device)]
            acquire = env_ids < self.n_acq
            start = torch.where(acquire, start, m.clip_start[clips])
            end = torch.where(acquire, end, m.clip_end[clips])
        frames = start + (torch.rand(n, device=env_ids.device) * (end - start)).long()
        return frames, m.frame_bin[frames]
