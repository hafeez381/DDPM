"""
diffusion/ddpm.py
=================
Implements the full ancestral DDPM sampling loop.

Indexing convention:
  - The loop variable `i` is 1-indexed (matches the math and p_sample_step).
  - At each iteration we build a tensor of shape (B,) filled with `i`.
"""

import torch
import torch.nn as nn
from tqdm import tqdm

from diffusion.schedule  import NoiseSchedule
from diffusion.posterior import compute_beta_tilde, p_sample_step


@torch.no_grad()
def sample_ancestral(
    model,
    schedule,
    beta_tilde,
    num_samples,
    image_shape = (1, 28, 28),
    device = "mps",
    show_progress = True,
):
    model.eval()
    C, H, W = image_shape
    B = num_samples

    # Step 1: x_L ~ N(0, I)  — start from pure Gaussian noise
    x = torch.randn(B, C, H, W, device=device)

    # Step 2: Loop backward from i = L to i = 1  (1-indexed)
    timesteps = range(schedule.L, 0, -1)
    if show_progress:
        timesteps = tqdm(timesteps, desc="Sampling", leave=False,
                         total=schedule.L, unit="step")

    for i in timesteps:
        # Build a (B,) integer tensor filled with the current 1-indexed timestep
        # This matches the convention expected by p_sample_step and the U-Net.
        i_tensor = torch.full((B,), i, dtype=torch.long, device=device)

        # Predict noise:  ε̂ = ε_θ(x_i, i)
        eps_hat = model(x, i_tensor)

        # Reverse step: x_{i-1} ~ p_θ(x_{i-1} | x_i)
        # Uses β̃_i for stochastic noise (constraint #4); no noise at i=1.
        x = p_sample_step(x, i_tensor, eps_hat, schedule, beta_tilde)

    # x is now x_0
    return x
