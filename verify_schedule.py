"""
verify_schedule.py
==================
Schedule plots and forward-process empirical check.

The script:
  1. Builds the linear beta schedule and NoiseSchedule.
  2. Plots ᾱ_i and SNR(i) across all L timesteps → outputs/schedule_plots.png
  3. Fixes a real MNIST image x0, picks several timesteps, and confirms that
     the empirical mean and variance of q(x_i | x0) match the theoretical
     values from Eq (2).
"""

import os
import torch
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np

from diffusion.schedule import make_beta_schedule, NoiseSchedule
from diffusion.forward  import q_sample

# Configuration
L        = 1000        # Total diffusion timesteps
BETA_MIN = 1e-4        # β₁
BETA_MAX = 0.02        # β_L
N_SAMPLES = 4000       # Monte-Carlo draws for empirical verification
SEED     = 42
OUTPUT_DIR  = "./outputs"
OUTPUT_PLOT = os.path.join(OUTPUT_DIR, "schedule_plots.png")
DATA_ROOT   = "./data"


def build_and_inspect_schedule():
    """
    Create the linear beta schedule and print min/max diagnostics.
    """
    betas = make_beta_schedule(L, BETA_MIN, BETA_MAX, schedule_type="linear")
    schedule = NoiseSchedule(betas, device="cpu")

    print("Schedule diagnostics")
    print(repr(schedule))
    print()
    print(f"  betas         min={schedule.betas.min():.4e}  max={schedule.betas.max():.4e}")
    print(f"  alphas        min={schedule.alphas.min():.4f}  max={schedule.alphas.max():.4f}")
    print(f"  alpha_bars    min={schedule.alpha_bars.min():.4f}  max={schedule.alpha_bars.max():.4f}")
    print(f"  SNR           min={schedule.snr.min():.4f}  max={schedule.snr.max():.4e}")
    print()

    assert (schedule.betas > 0).all() and (schedule.betas < 1).all(), \
        "beta_i must be in (0, 1)"
    assert (schedule.alpha_bars > 0).all() and (schedule.alpha_bars < 1).all(), \
        "alpha_bar_i must be in (0, 1)"
    assert (schedule.snr > 0).all(), "SNR must be positive"
    # At the final timestep, ᾱ_L should be small (close to 0) — nearly pure noise
    assert schedule.alpha_bars[-1] < 0.02, \
        f"ᾱ_L = {schedule.alpha_bars[-1]:.4f} is too large; schedule does not reach noise regime"
    print("✓ Schedule constraints satisfied (betas, alpha_bars, SNR all in valid range)")
    return schedule


def plot_schedule(schedule, path):
    """
    Save two-panel figure: ᾱ_i and SNR(i) vs. timestep i.

    Parameters
    ----------
    schedule : NoiseSchedule
    path     : str — Output PNG file path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # 1-indexed array of timesteps for the x-axis
    timesteps = np.arange(1, schedule.L + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("DDPM Linear Schedule Diagnostics", fontsize=14, fontweight="bold")

    # Panel 1 — ᾱ_i
    ax = axes[0]
    ax.plot(timesteps, schedule.alpha_bars.numpy(), color="steelblue", lw=1.5)
    ax.set_xlabel("Timestep  i  (1-indexed)")
    ax.set_ylabel(r"$\bar{\alpha}_i$")
    ax.set_title(r"Signal power $\bar{\alpha}_i$ vs. timestep")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # Panel 2 — SNR(i)
    ax = axes[1]
    ax.plot(timesteps, schedule.snr.numpy(), color="darkorange", lw=1.5)
    ax.set_xlabel("Timestep  i  (1-indexed)")
    ax.set_ylabel(r"$\mathrm{SNR}(i) = \bar{\alpha}_i / (1 - \bar{\alpha}_i)$")
    ax.set_title("Signal-to-Noise Ratio vs. timestep")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Schedule plots saved → {path}")


def verify_forward_process(schedule, x0_single):
    """
    Empirically verify Equation (2): E[x_i | x0] and Var[x_i | x0].

    Given a single clean image x0, we draw N_SAMPLES independent noised
    samples at each test timestep and check:

      Theoretical mean:  √ᾱ_i · x0          (per-pixel)
      Theoretical var :  (1 - ᾱ_i)           (scalar, same for all pixels)

    Parameters
    ----------
    schedule    : NoiseSchedule
    x0_single   : torch.Tensor, shape (1, C, H, W) — a single clean image.
    """
    # Test at 1-indexed timesteps (for early, mid, late noise levels)
    test_timesteps = [1, 100, 250, 500, 750, 999, 1000]

    print()
    print("Empirical verification of Eq (2):  q(x_i | x0)")
    print("-" * 60)
    fmt = "{:>5}  {:>10.6f}  {:>10.6f}   {:>10.6f}  {:>10.6f}   {:>6}"
    print(f"{'i':>5}  {'E_mean':>10}  {'T_mean':>10}   {'E_var':>10}  {'T_var':>10}   {'Pass?':>6}")
    print("-" * 60)

    # Expand x0 to (N_SAMPLES, C, H, W) for batched q_sample
    x0_batch = x0_single.expand(N_SAMPLES, -1, -1, -1)

    for i_val in test_timesteps:
        # 1-indexed timestep tensor, same value repeated N_SAMPLES times
        i_tensor = torch.full((N_SAMPLES,), i_val, dtype=torch.long)  # (N,)
        t_idx    = i_val - 1  # 0-indexed for schedule lookup

        # Sample N_SAMPLES noised images:  shape (N, C, H, W)
        eps_batch = torch.randn_like(x0_batch)
        xi_batch  = q_sample(x0_batch, i_tensor, eps_batch, schedule)

        # Mean check
        # Theoretical mean: E[x_i | x0] = √ᾱ_i · x0
        # We check this in aggregate: mean over (N, C, H, W) should equal
        # √ᾱ_i · mean(x0)  (since mean of ε is 0)
        empirical_mean  = xi_batch.mean().item()
        theoretical_mean = (schedule.sqrt_alpha_bars[t_idx] * x0_single).mean().item()

        # Variance check
        # Theoretical variance of (x_i - √ᾱ_i·x0):  Var = (1 - ᾱ_i)
        # The noise part is √(1-ᾱ_i)·ε, so its variance is (1 - ᾱ_i)·Var(ε) = (1-ᾱ_i)
        noise_component = xi_batch - schedule.sqrt_alpha_bars[t_idx] * x0_single
        empirical_var   = noise_component.var().item()
        theoretical_var = (1.0 - schedule.alpha_bars[t_idx]).item()

        # Tolerance check
        mean_ok = abs(empirical_mean - theoretical_mean) < 0.05
        var_ok  = abs(empirical_var  - theoretical_var)  < 0.05
        passed  = "  ✓" if (mean_ok and var_ok) else "  ✗ FAIL"

        print(fmt.format(i_val, empirical_mean, theoretical_mean,
                         empirical_var, theoretical_var, passed))


if __name__ == "__main__":
    torch.manual_seed(SEED)

    # Build schedule
    schedule = build_and_inspect_schedule()

    # Plot schedule diagnostics
    plot_schedule(schedule, OUTPUT_PLOT)

    # Load one real MNIST image for the forward-process check
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=(0.5,), std=(0.5,)),  # → [-1, 1]
    ])
    dataset = torchvision.datasets.MNIST(
        root=DATA_ROOT, train=True, download=True, transform=transform
    )
    x0_pil, _ = dataset[0]                         # (1, 28, 28), in [-1, 1]
    x0_single  = x0_pil.unsqueeze(0)               # (1, 1, 28, 28)
    print(f"\nUsing x0 shape: {x0_single.shape}, min={x0_single.min():.3f}, max={x0_single.max():.3f}")

    # Empirical forward-process verification
    verify_forward_process(schedule, x0_single)
