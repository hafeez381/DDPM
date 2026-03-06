"""
eval.py
=======
Task 6: Sampling ablation and DDIM extension evaluation.

Loads the trained checkpoint and generates three grids:
  1. outputs/grid_ddpm_1000.png
  2. outputs/grid_ddpm_ablation_50.png
  3. outputs/grid_ddim_50.png

Also saves:
  - outputs/trajectory_ddpm.png
  - outputs/trajectory_ddim.png

Usage:
    python eval.py
    python eval.py --ckpt outputs/checkpoint_epoch0055.pt
"""
import os
import argparse
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from diffusion.schedule  import make_beta_schedule, NoiseSchedule
from diffusion.posterior import compute_beta_tilde
from diffusion.ddpm      import (
    get_timestep_sequence,
    sample_ancestral,
    sample_ddim,
)
from models.unet import UNet
from train import save_sample_grid


DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
L = 1000
BETA_MIN = 1e-4
BETA_MAX = 0.02
NUM_SAMPLES = 64
NROW = 8
OUTPUT_DIR = "./outputs"
SEED = 0


def build_model_and_schedule(ckpt_path):
    betas = make_beta_schedule(L, BETA_MIN, BETA_MAX)
    schedule = NoiseSchedule(betas, device=DEVICE)
    beta_tilde = compute_beta_tilde(schedule)

    model = UNet(in_ch=1, base_ch=32, ch_mult=(1, 2, 4), emb_dim=128).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    epoch = ckpt.get("epoch", "?")
    loss = ckpt.get("loss_history", [None])[-1]
    print(f"Loaded checkpoint: epoch={epoch+1}, final loss={loss:.6f}")
    return model, schedule, beta_tilde


def save_trajectory_grid(traj, path, title="Denoising Trajectory"):
    """
    Save a 1-row grid of intermediate x_i snapshots.
    """
    sorted_keys = sorted(traj.keys(), reverse=True)
    n = len(sorted_keys)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, k in zip(axes, sorted_keys):
        img = traj[k][0, 0].numpy()
        img = (img.clip(-1, 1) + 1) / 2
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"i={k}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Trajectory saved → {path}")


def main(ckpt_path):
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {ckpt_path}\n")

    model, schedule, beta_tilde = build_model_and_schedule(ckpt_path)

    # 1. Standard DDPM, 1000 steps
    print("[ 1/3 ] Standard DDPM — 1000 steps ...")
    torch.manual_seed(SEED)
    x0_ddpm, traj_ddpm = sample_ancestral(
        model, schedule, beta_tilde,
        num_samples=NUM_SAMPLES, device=DEVICE,
        save_trajectory=True,
    )
    save_sample_grid(x0_ddpm, f"{OUTPUT_DIR}/grid_ddpm_1000.png")
    save_trajectory_grid(traj_ddpm, f"{OUTPUT_DIR}/trajectory_ddpm.png",
                         title="DDPM 1000-step Denoising Trajectory")

    # 2. DDPM ablation — 50 skipped steps
    print("\n[ 2/3 ] DDPM Ablation — 50 steps (step-skipping) ...")
    tau_50 = get_timestep_sequence(50, total_timesteps=L)
    torch.manual_seed(SEED)
    x0_ablation = sample_ancestral(
        model, schedule, beta_tilde,
        num_samples=NUM_SAMPLES, device=DEVICE,
        tau=tau_50,
    )
    save_sample_grid(x0_ablation, f"{OUTPUT_DIR}/grid_ddpm_ablation_50.png")

    # 3. DDIM — 50 deterministic steps
    print("\n[ 3/3 ] DDIM — 50 steps (deterministic) ...")
    torch.manual_seed(SEED)
    x0_ddim, traj_ddim = sample_ddim(
        model, schedule,
        num_samples=NUM_SAMPLES, device=DEVICE,
        num_steps=50, save_trajectory=True,
    )
    save_sample_grid(x0_ddim, f"{OUTPUT_DIR}/grid_ddim_50.png")
    save_trajectory_grid(traj_ddim, f"{OUTPUT_DIR}/trajectory_ddim.png",
                         title="DDIM 50-step Denoising Trajectory")


    print("\n✓ All eval outputs saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="outputs/checkpoint_epoch0055.pt")
    args = parser.parse_args()
    main(args.ckpt)
