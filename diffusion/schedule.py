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
    Build a variance schedule {beta_i}_{i=1}^{L}.

    This implements the **linear schedule** from the baseline configuration:
      beta_i = beta_min + (i-1) / (L-1) * (beta_max - beta_min)
    which is the same as ``torch.linspace(beta_min, beta_max, L)``.

    Indexing note
    -------------
    The returned tensor `betas` is 0-indexed:
      betas[0]   ↔  β₁  (smallest variance, early noising step)
      betas[L-1] ↔  β_L (largest variance, final noising step)

    Parameters
    ----------
    L           : int   — Number of diffusion timesteps (e.g. 1000).
    beta_min    : float — Minimum variance β₁ (default 1e-4).
    beta_max    : float — Maximum variance β_L (default 0.02).
    schedule_type : str — 'linear' (only option in Task 1).

    Returns
    -------
    betas : torch.Tensor, shape (L,), dtype float32
        β_i values in increasing order from β_min to β_max.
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
    Precomputes and stores all scalar tensors derived from {beta_i} that are
    needed throughout training and sampling.

    Precomputed quantities (all stored as 1-D tensors of length L):

      alphas[t]              = α_{t+1}          = 1 - β_{t+1}
      alpha_bars[t]          = ᾱ_{t+1}          = ∏_{j=0..t} α_{j+1}
      sqrt_alpha_bars[t]     = √ᾱ_{t+1}         — coefficient on x₀ in Eq (2)
      sqrt_one_minus_ab[t]   = √(1 - ᾱ_{t+1})   — coefficient on ε  in Eq (2)
      recip_sqrt_alphas[t]   = 1/√α_{t+1}       — used in reverse mean Eq (8)
      log_one_minus_ab[t]    = log(1 - ᾱ_{t+1}) — numerically stable log

    Indexing note
    -------------
    All arrays use 0-indexed convention:  array[t]  ↔  math subscript (t+1).

    Parameters
    ----------
    betas  : torch.Tensor, shape (L,) — β values from `make_beta_schedule`.
    device : str or torch.device      — Target device ('mps').
    """

    def __init__(self, betas, device = "mps"):
        self.L = betas.shape[0]
        self.device = device
        betas = betas.to(device)

        # Eq (1): α_i := 1 - β_i
        # alphas[t] = α_{t+1}
        self.betas = betas
        self.alphas = 1.0 - betas

        # ᾱ_i := ∏_{j=1}^{i} α_j  (cumulative product)
        # alpha_bars[t] = ᾱ_{t+1}
        # Note: ᾱ_0 := 1 by convention (not stored; accessed as sentinel)
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        # √ᾱ_i : coeff(x₀) in the forward marginal Eq (2)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)

        # √(1 - ᾱ_i): coeff(ε) in the forward marginal Eq (2)
        self.sqrt_one_minus_ab = torch.sqrt(1.0 - self.alpha_bars)

        # 1/√α_i : used in the reverse mean formula Eq (8)
        self.recip_sqrt_alphas = 1.0 / torch.sqrt(self.alphas)

        # log(1 - ᾱ_i) : used for posterior calculations Eq (6) and (7)
        self.log_one_minus_ab = torch.log(1.0 - self.alpha_bars)

        # SNR(i) = ᾱ_i / (1 - ᾱ_i)
        self.snr = self.alpha_bars / (1.0 - self.alpha_bars)

    def to(self, device):
        """Move all tensors to the specified device (in-place)."""
        self.device = device
        for attr in [
            "betas", "alphas", "alpha_bars", "sqrt_alpha_bars",
            "sqrt_one_minus_ab", "recip_sqrt_alphas", "log_one_minus_ab",
            "snr",
        ]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self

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

    Note: Must convert to 0-indexed (subtract 1) before using as tensor indices.

    Conversion:
        t_idx = i - 1  (0-indexed tensor index)
        i     = t_idx + 1  (1-indexed math timestep)

    Parameters
    ----------
    batch_size : int                    — Number of timesteps to sample.
    L          : int                    — Total number of diffusion steps.
    device     : str or torch.device    — Target device.

    Returns
    -------
    i : torch.Tensor, shape (batch_size,), dtype torch.long
        1-indexed timesteps sampled uniformly from {1, ..., L}.
    """
    # torch.randint(1, L+1, ...) samples from {1, 2, ..., L} — correct.
    return torch.randint(1, L + 1, (batch_size,), device=device, dtype=torch.long)
