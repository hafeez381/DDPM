"""
diffusion/posterior.py
======================
Implements the true forward posterior q(x_{i-1} | x_i, x_0) and the learned
reverse-step for DDPM.
"""

import torch
from diffusion.schedule import NoiseSchedule


def compute_beta_tilde(schedule):
    """
    Precompute the true posterior variance β̃_i, torch.Tensor of shape (L, ) for all i ∈ {1, ..., L}, Equation (6).
    """
    # Create a shifted alpha_bar array so that index 't' gives us ᾱ_{t} (ᾱ_{i-1}).
    # We define ᾱ_0 = 1.0 (the clean image state), prepend it to alpha_barsm and drop the last one.
    alpha_bar_prev = torch.cat([torch.ones(1, device=schedule.device), schedule.alpha_bars[:-1]])

    beta_tilde = (1.0 - alpha_bar_prev) / (1.0 - schedule.alpha_bars) * schedule.betas

    # Clip to β_1 at i=1 so that β̃_1 = β_1
    # Without this clip, beta_tilde[0] = 0 which causes log(0) = -∞ during sampling.
    beta_tilde = beta_tilde.clamp(min=schedule.betas[0])
    return beta_tilde


def q_posterior_mean_var(x0, xi, i, schedule, beta_tilde):
    """
    Compute the true forward posterior parameters q(x_{i-1} | x_i, x_0).
    """
    assert (i >= 1).all() and (i <= schedule.L).all(), \
        f"Timesteps must be in [1, L={schedule.L}]; got {i.min()}-{i.max()}"

    # Convert to 0-indexed for tensor code
    t_idx = i - 1

    # Get ᾱ_{i-1} for the current batch
    L = schedule.L
    alpha_bar_prev_all = torch.cat(
        [torch.ones(1, device=schedule.device), schedule.alpha_bars[:-1]]
    )  # shape (L,)

    # Extract all required constants for this specific timestep
    alpha_bar_i = schedule.alpha_bars[t_idx]
    alpha_bar_im1 = alpha_bar_prev_all[t_idx]
    alpha_i = schedule.alphas[t_idx]
    beta_i = schedule.betas[t_idx]
    bt = beta_tilde[t_idx]

    # Coefficients for Eq (7)
    coeff_x0 = torch.sqrt(alpha_bar_im1) * beta_i / (1.0 - alpha_bar_i)   # (B,)
    coeff_xi = torch.sqrt(alpha_i) * (1.0 - alpha_bar_im1) / (1.0 - alpha_bar_i)  # (B,)

    # Reshape to (B, 1, 1, 1) for broadcasting with (B, C, H, W)
    coeff_x0 = coeff_x0.view(-1, 1, 1, 1)
    coeff_xi = coeff_xi.view(-1, 1, 1, 1)

    # Eq (7): posterior mean
    mu_tilde = coeff_x0 * x0 + coeff_xi * xi

    return mu_tilde, bt


def predict_x0_from_eps(xi, i, eps_hat, schedule):
    """
    Reconstruct x̂_0 from a noisy image x_i and a predicted noise ε̂.

    Inverting Eq (2):
        x_i = √ᾱ_i · x_0 + √(1 - ᾱ_i) · ε ⟹  x̂_0 = (x_i - √(1 - ᾱ_i) · ε̂) / √ᾱ_i
    """
    t_idx = i - 1
    sqrt_ab = schedule.sqrt_alpha_bars[t_idx].view(-1, 1, 1, 1)
    sqrt_1mab = schedule.sqrt_one_minus_ab[t_idx].view(-1, 1, 1, 1)
    x0_hat = (xi - sqrt_1mab * eps_hat) / sqrt_ab
    return x0_hat


def p_mean_from_eps(xi, i, eps_hat, schedule):
    """
    Compute the network's predicted mean μ_θ(x_i, i) using the ε-parameterization
    for the next reverse step.
    """
    t_idx = i - 1  # convert to 0-indexed

    # Extract per-sample scalars — shape (B,)
    recip_sqrt_a = schedule.recip_sqrt_alphas[t_idx]
    beta_i = schedule.betas[t_idx]
    sqrt_1mab = schedule.sqrt_one_minus_ab[t_idx]

    # Reshape to (B, 1, 1, 1) for broadcasting with (B, C, H, W)
    recip_sqrt_a = recip_sqrt_a.view(-1, 1, 1, 1)
    beta_i = beta_i.view(-1, 1, 1, 1)
    sqrt_1mab = sqrt_1mab.view(-1, 1, 1, 1)

    # Eq (8)
    mu_theta = recip_sqrt_a * (xi - beta_i / sqrt_1mab * eps_hat)  # (B, C, H, W)
    return mu_theta


# Single reverse sampling step

def p_sample_step(xi, i, eps_hat, schedule, beta_tilde):
    """
    Sample x_{i-1} from the learned reverse distribution p_θ(x_{i-1} | x_i).
    """
    # 1. Compute reverse mean μ_θ, Eq (8)
    mu = p_mean_from_eps(xi, i, eps_hat, schedule)  # (B, C, H, W)

    t_idx = i - 1  # 0-indexed

    # β̃_i per sample, reshaped to (B, 1, 1, 1) for broadcasting
    bt = beta_tilde[t_idx].view(-1, 1, 1, 1)

    # 2. Add noise: 1.0 for i > 1, 0.0 for i == 1 (no noise at the final step)
    noise_mask = (i > 1).float().view(-1, 1, 1, 1)
    z = torch.randn_like(xi)

    # x_{i-1} = μ_θ + √β̃_i · z · mask
    # Using true posterior variance β̃_i
    x_prev = mu + torch.sqrt(bt) * z * noise_mask

    return x_prev
