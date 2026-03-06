"""
diffusion/forward.py
====================
Implements the closed-form forward (noising) process q(x_i | x_0) for DDPM.
"""

import torch
from diffusion.schedule import NoiseSchedule


def q_sample(x0, i, eps, schedule):
    """
    Draw a noised sample x_i from the closed-form forward marginal q(x_i | x_0).

    Indexing convention
    -------------------
    `i` is 1-indexed (values in {1, ..., L}), matching the math.
    We convert to 0-indexed before accessing schedule tensors:
        t_idx = i - 1 → schedule.sqrt_alpha_bars[t_idx]

    Broadcasting note
    -----------------
    x0 has shape (B, C, H, W).  The schedule scalars extracted for a batch
    have shape (B,).  We reshape them to (B, 1, 1, 1) before multiplication
    so that the scalar applies uniformly across all spatial positions and
    channels of each sample in the batch.

    Parameters
    ----------
    x0       : torch.Tensor, shape (B, C, H, W) — clean images in [-1, 1].
    i        : torch.Tensor, shape (B,), dtype long — 1-indexed timesteps.
    eps      : torch.Tensor, shape (B, C, H, W) — noise ε ~ N(0, I).
    schedule : NoiseSchedule — precomputed schedule on the correct device.

    Returns
    -------
    x_i : torch.Tensor, shape (B, C, H, W)
        Noised images at timestep i, distributed as q(x_i | x₀).
    """
    # Validate inputs
    assert x0.shape == eps.shape, (
        f"x0 and eps must have the same shape; got {x0.shape} vs {eps.shape}"
    )
    assert i.shape == (x0.shape[0],), (
        f"i must have shape (B,) = ({x0.shape[0]},); got {i.shape}"
    )
    assert (i >= 1).all() and (i <= schedule.L).all(), (
        f"Timesteps i must be in [1, L={schedule.L}]; got min={i.min()}, max={i.max()}"
    )

    # Convert 1-indexed timesteps to 0-indexed tensor indices
    # t_idx[b] = i[b] - 1  ∈ {0, ..., L-1}
    t_idx = i - 1  # shape (B,)

    # Extract per-sample √ᾱ_i and √(1 - ᾱ_i) scalars
    # Shape: (B,) - one scalar per sample in the batch.
    sqrt_ab   = schedule.sqrt_alpha_bars[t_idx]
    sqrt_1mab = schedule.sqrt_one_minus_ab[t_idx]

    # Reshape scalars for broadcasting with (B, C, H, W) tensors
    # Without .view(-1, 1, 1, 1), PyTorch would broadcast incorrectly
    # (it would try to match the (B,) on the last dim, not the batch dim).
    sqrt_ab   = sqrt_ab.view(-1, 1, 1, 1)    # (B, 1, 1, 1)
    sqrt_1mab = sqrt_1mab.view(-1, 1, 1, 1)  # (B, 1, 1, 1)

    # Eq (2)
    x_i = sqrt_ab * x0 + sqrt_1mab * eps   # (B, C, H, W)

    return x_i


def sample_forward_batch(x0, schedule, i=None):
    """
    Helper function that jointly samples (i, eps, x_i) for a batch of
    clean images x0.

    Parameters
    ----------
    x0       : torch.Tensor, shape (B, C, H, W) — clean images in [-1, 1].
    schedule : NoiseSchedule — precomputed schedule on the correct device.
    i        : torch.Tensor, shape (B,), optional.
                If provided, uses these 1-indexed timesteps; otherwise samples
                uniformly from {1, ..., L}.

    Returns
    -------
    i   : torch.Tensor, shape (B,), dtype long — 1-indexed timesteps used.
    eps : torch.Tensor, shape (B, C, H, W)     — sampled noise ε ~ N(0, I).
    x_i : torch.Tensor, shape (B, C, H, W)     — noised images at timestep i.
    """
    B = x0.shape[0]
    device = x0.device

    if i is None:
        # sample_timesteps returns 1-indexed i ∈ {1, ..., L}
        from diffusion.schedule import sample_timesteps
        i = sample_timesteps(B, schedule.L, device=device)  # (B,)

    # Sample noise ε ~ N(0, I), same shape as x0
    eps = torch.randn_like(x0)  # (B, C, H, W)

    # Apply Eq (2)
    x_i = q_sample(x0, i, eps, schedule)  # (B, C, H, W)

    return i, eps, x_i
