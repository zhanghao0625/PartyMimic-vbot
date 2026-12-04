"""Extreme-RGMT §V.B, Eqs. (20)–(30), applied to a recent simulator rollout.

Run selection outside the CUDA graph because the number of bin-fragment pairs
varies. The learner samples legal imagination starts from the resulting pool.
"""

import torch


@torch.no_grad()
def gae(rewards: torch.Tensor, done: torch.Tensor, values: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    """Raw advantages (Eq. 21) for [time, env] rewards and [time + 1, env] values.

    The final row bootstraps unfinished episodes. At a reset, neither the
    next episode's value nor its advantage belongs to the previous episode.
    """
    if rewards.ndim != 2 or done.shape != rewards.shape or values.shape != (len(rewards) + 1, rewards.size(1)):
        raise ValueError("expected rewards and done [T,N], values [T+1,N]")
    discounts = gamma * (~done.bool()).float()
    delta = rewards.float() + discounts * values[1:].float() - values[:-1].float()
    adv = torch.empty_like(delta)
    tail = torch.zeros_like(values[-1], dtype=delta.dtype)
    for step in reversed(range(len(delta))):
        tail = delta[step] + lam * discounts[step] * tail
        adv[step] = tail
    return adv


@torch.no_grad()
def select_pool(
    raw_adv: torch.Tensor,
    bins: torch.Tensor,
    done: torch.Tensor,
    difficulty: torch.Tensor,
    valid: torch.Tensor,
    top_fraction: float = 0.05,
    *, stats: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sampling probabilities and group-normalized advantages, both [T,N].

    Inputs are chronological [T,N] acquisition transitions and a [num_bins]
    table of B*p (Eq. 20). The PartyMimic start mask applies only after
    fragment selection. All-zero probabilities signal ordinary sampling.
    """
    if raw_adv.ndim != 2 or not (raw_adv.shape == bins.shape == done.shape == valid.shape):
        raise ValueError("expected matching [T,N] rollout tensors")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")

    raw = raw_adv.float().flatten()
    bin_id = bins.long().flatten()
    weight = difficulty.float()[bin_id]
    hard = weight > 1

    # Eqs. (22)–(23). Population variance and epsilon are implementation
    # choices. Empty and singleton groups have no advantage spread.
    normalized = torch.zeros_like(raw)
    for group in (hard, ~hard):
        count = group.sum().clamp_min(1)
        mean = torch.where(group, raw, 0.0).sum() / count
        centered = torch.where(group, raw - mean, 0.0)
        std = (centered.square().sum() / count).sqrt()
        normalized += centered / (std + 1e-8)

    # Eqs. (24)–(25). A terminal transition belongs to the ending fragment.
    # The environment index distinguishes simultaneous fragments.
    size = raw.numel()
    envs = torch.arange(done.size(1), device=done.device)
    episode = done.long().cumsum(0) - done.long()
    fragment = (episode * done.size(1) + envs).flatten()
    keys = bin_id * size + fragment
    pairs, inverse = torch.unique(keys[hard], sorted=True, return_inverse=True)
    if stats is not None:
        stats.update(star_bins=0, star_candidates=0, star_retained=0, star_pool_size=0)
    if not pairs.numel():
        return torch.zeros_like(raw_adv, dtype=raw.dtype), normalized.view_as(raw_adv)
    scores = raw.new_zeros(pairs.shape)
    scores.scatter_reduce_(0, inverse, raw[hard], reduce="mean", include_self=False)

    # Eq. (26). Rank within each bin by raw mean advantage. Stable sorting
    # resolves equal scores in ascending fragment-ID order.
    pair_bins = pairs // size
    order = scores.argsort(descending=True, stable=True)
    order = order[pair_bins[order].argsort(stable=True)]
    _, group_id, counts = torch.unique_consecutive(pair_bins, return_inverse=True, return_counts=True)
    offsets = counts.cumsum(0) - counts
    ranks = torch.arange(len(pairs), device=raw.device) - offsets[group_id]
    keep = ranks < (counts.float() * top_fraction).ceil().long().clamp_min(1)[group_id]
    selected = torch.zeros(size, dtype=torch.bool, device=raw.device)
    retained = pairs[order[keep]]
    selected.index_fill_(0, retained % size, True)

    # Eqs. (27), (29)–(30). Include the entire selected fragment, even its
    # easier bins. Each eligible transition receives the fragment mean.
    eta = weight.new_zeros(size)
    eta.scatter_reduce_(0, fragment, weight, reduce="mean", include_self=False)
    pool = torch.where(selected[fragment] & valid.bool().flatten(), eta[fragment], 0.0)
    pool /= pool.sum().clamp_min(torch.finfo(pool.dtype).tiny)
    if stats is not None:
        # Count bin/fragment pairs before deduplication, and eligible transitions after.
        stats.update(star_bins=len(counts), star_candidates=len(pairs), star_retained=len(retained),
                     star_pool_size=torch.count_nonzero(pool))
    return pool.view_as(raw_adv), normalized.view_as(raw_adv)
