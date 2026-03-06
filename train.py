"""
train.py
========
Task 4: Training loop for DDPM with the simple noise-prediction objective.

Usage:
    conda run -n dl python train.py              # 5 epochs (quick verification)
    conda run -n dl python train.py --epochs 50  # full training run
    conda run -n dl python train.py --resume outputs/checkpoint_epoch0005.pt --epochs 50  # resume from epoch 5 for 55 total epochs
"""

import os
import argparse
import math
import torch
import torchvision
import torchvision.transforms as T
from torchvision.utils import save_image, make_grid
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from diffusion.schedule  import make_beta_schedule, NoiseSchedule, sample_timesteps
from diffusion.forward   import q_sample
from diffusion.posterior import compute_beta_tilde
from diffusion.ddpm      import sample_ancestral
from models.unet         import UNet


DEVICE     = "mps" if torch.backends.mps.is_available() else "cpu"

L = 1000
BETA_MIN = 1e-4
BETA_MAX = 0.02
LR = 2e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
NUM_WORKERS = 2
DATA_ROOT = "./data"
OUTPUT_DIR = "./outputs"
SEED = 42

# Image config (MNIST grayscale)
IN_CH = 1
IMG_SIZE = 28


def build_dataloader(batch_size, data_root):
    """
    MNIST DataLoader with [-1, 1] normalisation.
    """
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=(0.5,), std=(0.5,)),
    ])
    dataset = torchvision.datasets.MNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE != "cpu"),
        drop_last=True,
        persistent_workers=True,
    )


def save_sample_grid(x0_gen, path, nrow=8):
    """
    Rescale generated images from [-1,1] → [0,1] and save as a PNG grid.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imgs = (x0_gen.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(imgs, path, nrow=nrow, padding=2)
    print(f"  Sample grid saved → {path}")


def train(epochs, resume_path=None):
    """
    Main training loop for DDPM (L_simple objective, Eq 9).
    """
    torch.manual_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Device        : {DEVICE}")
    print(f"Epochs        : {epochs}")
    print(f"Batch size    : {BATCH_SIZE}")

    # Schedule
    betas = make_beta_schedule(L, BETA_MIN, BETA_MAX)
    schedule = NoiseSchedule(betas, device=DEVICE)
    beta_tilde = compute_beta_tilde(schedule)

    # Model
    model = UNet(in_ch=IN_CH, base_ch=32, ch_mult=(1, 2, 4), emb_dim=128).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params  : {n_params:,}  ({n_params/1e6:.2f} M)")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # resume from checkpoint
    start_epoch = 0
    loss_history = []

    if resume_path and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch  = ckpt["epoch"] + 1
        loss_history = ckpt.get("loss_history", [])
        print(f"Resumed from  : {resume_path}  (epoch {start_epoch})")

    # DataLoader
    loader = build_dataloader(BATCH_SIZE, DATA_ROOT)
    steps_per_epoch = len(loader)
    print(f"Steps/epoch   : {steps_per_epoch}")
    print()

    # Training
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch+1:>3}/{start_epoch+epochs}", unit="batch", leave=True)

        for x0, _ in pbar:
            # Step 1: Move clean images to device
            x0 = x0.to(DEVICE)
            B  = x0.shape[0]

            # Step 2: Sample timesteps i ~ Uniform{1,...,L}
            i = sample_timesteps(B, L, device=DEVICE)

            # Step 3: Sample noise ε ~ N(0, I)
            eps = torch.randn_like(x0)

            # Step 4: Compute noised image x_i via closed-form Eq (2)
            xi = q_sample(x0, i, eps, schedule)

            # Step 5: Predict noise  ε̂ = ε_θ(x_i, i)
            eps_hat = model(xi, i)

            # Step 6: L_simple = ||ε − ε̂||²  [Eq (9)]
            loss = torch.nn.functional.mse_loss(eps_hat, eps)

            # Step 7: Backpropagate and update
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Track loss
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / steps_per_epoch
        loss_history.append(avg_loss)
        print(f"  → Epoch {epoch+1} | avg loss = {avg_loss:.6f}")

        # Save checkpoint after every epoch
        ckpt_path = os.path.join(OUTPUT_DIR, f"checkpoint_epoch{epoch+1:04d}.pt")
        torch.save({
            "epoch"       : epoch,
            "model"       : model.state_dict(),
            "optimizer"   : optimizer.state_dict(),
            "loss_history": loss_history,
        }, ckpt_path)

    print()
    print(f"Training complete. Loss history: {[f'{l:.4f}' for l in loss_history]}")

    # Plot training loss curve
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history,
             marker="o", color="steelblue", lw=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Average MSE Loss  [Eq (9)]")
    plt.title("DDPM Training Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_plot_path = os.path.join(OUTPUT_DIR, "training_loss.png")
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()
    print(f"Loss curve saved → {loss_plot_path}")

    # Generate samples after training
    print()
    print(f"Generating 64 samples via ancestral sampling (L={L} steps)...")
    model.eval()
    x0_gen = sample_ancestral(
        model      = model,
        schedule   = schedule,
        beta_tilde = beta_tilde,
        num_samples = 64,
        image_shape = (IN_CH, IMG_SIZE, IMG_SIZE),
        device     = DEVICE,
        show_progress = True,
    )

    sample_path = os.path.join(OUTPUT_DIR,
                               f"epoch_{start_epoch + epochs}_samples.png")
    save_sample_grid(x0_gen, sample_path, nrow=8)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DDPM on MNIST")
    parser.add_argument("--epochs",  type=int,   default=5,
                        help="Number of training epochs (default: 5 for quick verify)")
    parser.add_argument("--resume",  type=str,   default=None,
                        help="Path to a checkpoint .pt file to resume from")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help=f"Batch size (default: {BATCH_SIZE})")
    args = parser.parse_args()

    if args.batch_size != BATCH_SIZE:
        BATCH_SIZE = args.batch_size

    train(epochs=args.epochs, resume_path=args.resume)
