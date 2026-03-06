"""
diffusion/schedule.py
=====================
Implements the linear variance schedule and all precomputed scalars for DDPM.

Mathematical conventions:
  - Assignment Timestep index : i ∈ {1, ..., L}  (1-indexed)
  - PyTorch tensor index      : t ∈ {0, ..., L-1}  (0-indexed, so t = i - 1)
  - Conversion                : t = i - 1  /  i = t + 1
"""

import torch


def make_beta_schedule(L, beta_min=1e-4, beta_max=0.02, schedule_type="linear"):
    """
    Build a variance schedule {beta_i}_{i=1}^{L}
    """
    if schedule_type == "linear":
        # Linear interpolation from beta_min to beta_max across L steps.
        # betas[t] = β_{t+1}  (0-indexed tensor → 1-indexed math)
        betas = torch.linspace(beta_min, beta_max, L, dtype=torch.float32)
    else:
        raise NotImplementedError(
            f"Schedule type '{schedule_type}' is not implemented. Use 'linear'."
        )

    assert betas.shape == (L,), f"Expected shape ({L},), got {betas.shape}"
    assert (betas > 0).all() and (betas < 1).all(), \
        "All beta_i must be in (0, 1)"
    return betas


class NoiseSchedule:
    """
    Precomputes and stores all scalar 1_D tensors (L,) derived from {beta_i} that are
    needed throughout training and sampling.
    """
    def __init__(self, betas, device = "mps"):
        self.L = betas.shape[0]
        self.device = device
        betas = betas.to(device)

        # Eq (1): α_i := 1 - β_i
        # alphas[t] = α_{t+1}
        self.betas = betas
        self.alphas = 1.0 - betas

        # alpha_bars[t] = ᾱ_{t+1} (cumulative product)
        # Note: ᾱ_0 = 1 (not stored)
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        # √ᾱ_i : coeff(x0) in the forward marginal Eq (2)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)

        # √(1 - ᾱ_i): coeff(ε) in the forward marginal Eq (2)
        self.sqrt_one_minus_ab = torch.sqrt(1.0 - self.alpha_bars)

        # 1/√α_i : used in the reverse mean formula Eq (8)
        self.recip_sqrt_alphas = 1.0 / torch.sqrt(self.alphas)

        # log(1 - ᾱ_i) : used for posterior calculations Eq (6) and (7)
        self.log_one_minus_ab = torch.log(1.0 - self.alpha_bars)

        # SNR(i) = ᾱ_i / (1 - ᾱ_i)
        self.snr = self.alpha_bars / (1.0 - self.alpha_bars)

    def __repr__(self):
        return (
            f"NoiseSchedule(L={self.L}, device={self.device}, "
            f"beta_min={self.betas[0].item():.4e}, "
            f"beta_max={self.betas[-1].item():.4e}, "
            f"alpha_bar_min={self.alpha_bars[-1].item():.4f}, "
            f"alpha_bar_max={self.alpha_bars[0].item():.4f})"
        )


def sample_timesteps(batch_size, L, device = "mps"):
    """
    Sample a batch of timesteps uniformly from the 1-indexed set {1, ..., L}.
    """
    return torch.randint(1, L + 1, (batch_size,), device=device, dtype=torch.long)
