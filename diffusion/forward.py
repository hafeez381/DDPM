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
    t_idx = i - 1

    # Extract per-sample √ᾱ_i and √(1 - ᾱ_i) scalars
    sqrt_ab   = schedule.sqrt_alpha_bars[t_idx]
    sqrt_1mab = schedule.sqrt_one_minus_ab[t_idx]

    # Reshape scalars to (B, 1, 1, 1) for broadcasting with (B, C, H, W) tensors
    sqrt_ab   = sqrt_ab.view(-1, 1, 1, 1)
    sqrt_1mab = sqrt_1mab.view(-1, 1, 1, 1)

    # Eq (2)
    x_i = sqrt_ab * x0 + sqrt_1mab * eps

    return x_i


def sample_forward_batch(x0, schedule, i=None):
    """Jointly samples (i, eps, x_i) for a batch of clean images x0."""
    B = x0.shape[0]
    device = x0.device
    if i is None:
        from diffusion.schedule import sample_timesteps
        i = sample_timesteps(B, schedule.L, device=device)
    eps = torch.randn_like(x0)
    x_i = q_sample(x0, i, eps, schedule)
    return i, eps, x_i
