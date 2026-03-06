"""
diffusion/ddpm.py
=================
Ancestral DDPM sampler and deterministic DDIM sampler.
"""

import torch
import torch.nn as nn
from tqdm import tqdm

from diffusion.schedule  import NoiseSchedule
from diffusion.posterior import compute_beta_tilde, p_sample_step


def get_timestep_sequence(num_steps, total_timesteps=1000):
    """
    Return a list of 1-indexed timesteps of length `num_steps` (sampling steps), evenly spaced
    from `total_timesteps` down to 1.
    """
    tau = torch.linspace(total_timesteps, 1, num_steps).round().long().tolist()
    return tau


@torch.no_grad()
def sample_ancestral(
    model,
    schedule,
    beta_tilde,
    num_samples,
    image_shape=(1, 28, 28),
    device="mps",
    show_progress=True,
    tau=None,
    save_trajectory=False,
):
    """
    Ancestral DDPM sampler.
    """
    model.eval()
    C, H, W = image_shape
    B = num_samples

    # Determine which timesteps to visit
    timesteps = tau if tau is not None else list(range(schedule.L, 0, -1))
    L = schedule.L

    # Trajectory checkpoints: {L, 3L/4, L/2, L/4, 1} expressed as set for O(1) lookup
    traj_targets = {L, 3*L//4, L//2, L//4, 1}
    traj = {} if save_trajectory else None

    # x_L ~ N(0, I)
    x = torch.randn(B, C, H, W, device=device)

    if save_trajectory and L in traj_targets:
        traj[L] = x.cpu()

    iterator = tqdm(timesteps, desc="Sampling (DDPM)", leave=False,
                    total=len(timesteps), unit="step") if show_progress else timesteps

    for i in iterator:
        i_tensor = torch.full((B,), i, dtype=torch.long, device=device)
        eps_hat  = model(x, i_tensor)
        x        = p_sample_step(x, i_tensor, eps_hat, schedule, beta_tilde)

        if save_trajectory and i in traj_targets:
            traj[i] = x.cpu()

    if save_trajectory:
        return x, traj
    return x


@torch.no_grad()
def sample_ddim(
    model,
    schedule,
    num_samples,
    device="mps",
    num_steps=50,
    image_shape=(1, 28, 28),
    show_progress=True,
    save_trajectory=False,
    eta=0.0,
):
    """
    Deterministic DDIM sampler.
    """
    model.eval()
    C, H, W = image_shape
    B = num_samples
    L = schedule.L

    # Build tau: [t_S, ..., t_1]  (1-indexed)
    tau = get_timestep_sequence(num_steps, total_timesteps=L)  # [1000,980,...,20]

    # Trajectory checkpoints
    traj_targets = {tau[0], tau[len(tau)//4], tau[len(tau)//2], tau[3*len(tau)//4], tau[-1]}
    traj = {} if save_trajectory else None

    # x_{t_S} ~ N(0, I)
    x = torch.randn(B, C, H, W, device=device)

    if save_trajectory and tau[0] in traj_targets:
        traj[tau[0]] = x.cpu()

    iterator = tqdm(range(len(tau)), desc="Sampling (DDIM)", leave=False,
                    total=len(tau), unit="step") if show_progress else range(len(tau))

    for s in iterator:
        t  = tau[s]
        tp = tau[s + 1] if s + 1 < len(tau) else 0

        i_tensor = torch.full((B,), t, dtype=torch.long, device=device)

        ab_t  = schedule.alpha_bars[t - 1]
        sqrt_ab_t  = ab_t.sqrt().view(1, 1, 1, 1)
        sqrt_1mab_t = (1.0 - ab_t).sqrt().view(1, 1, 1, 1)

        # Predict noise
        eps_hat = model(x, i_tensor)

        # Reconstruct x̂_0 from current x_t and predicted ε̂ [inverse of Eq (2)]
        x0_hat = (x - sqrt_1mab_t * eps_hat) / sqrt_ab_t
        x0_hat = x0_hat.clamp(-1.0, 1.0)

        if tp == 0:
            x = x0_hat
        else:
            # DDIM deterministic update
            ab_tp = schedule.alpha_bars[tp - 1]
            sqrt_ab_tp   = ab_tp.sqrt().view(1, 1, 1, 1)
            sqrt_1mab_tp = (1.0 - ab_tp).sqrt().view(1, 1, 1, 1)
            x = sqrt_ab_tp * x0_hat + sqrt_1mab_tp * eps_hat

        if save_trajectory and t in traj_targets:
            traj[t] = x.cpu()

    if save_trajectory:
        return x, traj
    return x
