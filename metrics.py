"""
metrics.py
==========
Task 7: Evaluation and reporting for the trained DDPM.

Runs four evaluation routines:
  1. Train a LeNet-style classifier on real MNIST, then use its penultimate
     layer as a feature extractor for FID/KID.
  2. Compute Dataset-FID and Dataset-KID between 2,000 real (test) images
     and 2,000 DDPM-generated images.
  3. Save a denoising trajectory strip (i ∈ {1000,750,500,250,1}).
  4. Memorization check: nearest-neighbor ℓ2 lookup in pixel space against
     the full training set for 8 generated samples.

Usage:
    python metrics.py
    python metrics.py --ckpt outputs/checkpoint_epoch0055.pt --n_fake 2000
"""

import os
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torchvision.utils import save_image, make_grid
from torch.utils.data import DataLoader, TensorDataset
from scipy.linalg import sqrtm
import matplotlib.pyplot as plt
from tqdm import tqdm

from diffusion.schedule  import make_beta_schedule, NoiseSchedule
from diffusion.posterior import compute_beta_tilde
from diffusion.ddpm      import sample_ancestral
from models.unet         import UNet


DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
L = 1000
BETA_MIN = 1e-4
BETA_MAX = 0.02
DATA_ROOT = "./data"
OUTPUT_DIR = "./outputs"
SEED = 42


class LeNetClassifier(nn.Module):
    """
    Small LeNet-style CNN for MNIST (28x28 grayscale, 10 classes).
    `embed(x)` returns the 128-d final activations.
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), # (1,28,28) to (16,28,28)
            nn.ReLU(),
            nn.MaxPool2d(2), # (16,14,14)
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # (32,14,14)
            nn.ReLU(),
            nn.MaxPool2d(2), # (32,7,7)
        )
        self.embed_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        h = self.features(x)
        h = self.embed_fc(h)
        return self.classifier(h)

    @torch.no_grad()
    def embed(self, x):
        """Return last 128-d activations. Input: (B,1,28,28) in [-1,1]."""
        h = self.features(x)
        return self.embed_fc(h)  # (B, 128)


def train_lenet(device, epochs=5, batch_size=256):
    """
    Train LeNetClassifier on real MNIST training set.
    Returns the trained (frozen) model on `device`.
    """
    transform = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    train_ds  = torchvision.datasets.MNIST(DATA_ROOT, train=True,
                                           download=True, transform=transform)
    loader    = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                           num_workers=2, pin_memory=(device != "cpu"),
                           drop_last=True)

    model = LeNetClassifier().to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"Training LeNet classifier for {epochs} epochs on {device} ...")
    for ep in range(epochs):
        model.train()
        correct, total, loss_sum = 0, 0, 0.0
        for x, y in tqdm(loader, desc=f"  LeNet epoch {ep+1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        acc = 100.0 * correct / total
        print(f"  Epoch {ep+1}: loss={loss_sum/len(loader):.4f}  acc={acc:.2f}%")

    # Validate on test set
    test_ds  = torchvision.datasets.MNIST(DATA_ROOT, train=False,
                                          download=True, transform=transform)
    test_ldr = DataLoader(test_ds, batch_size=512)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_ldr:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    print(f"  Test accuracy: {100*correct/total:.2f}%")

    # Freeze
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


@torch.no_grad()
def extract_embeddings(model, images, batch_size=512, device=DEVICE):
    """
    Run `model.embed` over a tensor of images in batches (N, 1, 28, 28) and extract embs (N,128)
    """
    embs = []
    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size].to(device)
        embs.append(model.embed(chunk).cpu().float())
    return torch.cat(embs, dim=0).numpy()


def compute_fid(emb_real, emb_fake):
    """
    Fréchet Inception Distance (on custom embeddings).
    """
    mu_r, mu_g = emb_real.mean(0), emb_fake.mean(0)
    sigma_r = np.cov(emb_real, rowvar=False)
    sigma_g = np.cov(emb_fake, rowvar=False)

    diff = mu_r - mu_g
    mean_sq = diff @ diff

    # Matrix square root via scipy
    covmean, _  = sqrtm(sigma_r @ sigma_g, disp=False)
    # take real part if sqrtm returns complex results due to numerical noise
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = mean_sq + np.trace(sigma_r + sigma_g - 2.0 * covmean)
    return float(fid)


def _poly_kernel(A, B, degree=3, gamma=None, coef0=1.0):
    """Polynomial kernel matrix: K(a,b) = (γ·<a,b> + c)^d"""
    if gamma is None:
        gamma = 1.0 / A.shape[1]
    K = (gamma * (A @ B.T) + coef0) ** degree
    return K


def compute_kid(emb_real, emb_fake, subset_size=1000, n_subsets=10):
    """
    Returns Kernel Inception Distance (polynomial MMD, unbiased estimator) mean and std.

    KID = E[MMD²(P_r, P_g)]
    """
    n_real = len(emb_real)
    n_fake = len(emb_fake)
    subset_size = min(subset_size, n_real, n_fake)

    mmd_scores = []
    rng = np.random.default_rng(SEED)

    for _ in range(n_subsets):
        idx_r = rng.choice(n_real, subset_size, replace=False)
        idx_g = rng.choice(n_fake, subset_size, replace=False)
        r = emb_real[idx_r]
        g = emb_fake[idx_g]

        K_rr = _poly_kernel(r, r)
        K_gg = _poly_kernel(g, g)
        K_rg = _poly_kernel(r, g)

        m = subset_size
        # Unbiased MMD²: remove diagonal from rr and gg terms
        mmd2 = (
            (np.sum(K_rr) - np.trace(K_rr)) / (m * (m - 1))
            + (np.sum(K_gg) - np.trace(K_gg)) / (m * (m - 1))
            - 2.0 * K_rg.mean()
        )
        mmd_scores.append(mmd2)

    return float(np.mean(mmd_scores)), float(np.std(mmd_scores))


@torch.no_grad()
def compute_class_entropy(classifier, fake_imgs, device, batch_size=512):
    """
    Classifier-based diversity check (Shannon entropy over predicted digit classes).

    Runs fake_imgs through the LeNet classifier, tallies predicted digit counts,
    then computes H = -sum(p_i * log(p_i)).  Max entropy = log(10) ≈ 2.303 nats
    (uniform across all 10 digits).

    Returns
    -------
    entropy : float   — Shannon entropy in nats
    counts  : list[int], length 10 — predicted count per digit class
    """
    all_preds = []
    for start in range(0, len(fake_imgs), batch_size):
        batch = fake_imgs[start:start + batch_size].to(device)
        logits = classifier(batch)          # (B, 10)
        preds  = logits.argmax(dim=1)       # (B,)
        all_preds.append(preds.cpu())
    all_preds = torch.cat(all_preds, dim=0)  # (N,)

    counts = [(all_preds == d).sum().item() for d in range(10)]
    total  = len(all_preds)
    probs  = [c / total for c in counts]
    # Shannon entropy (skip zero-probability classes to avoid log(0))
    entropy = -sum(p * math.log(p) for p in probs if p > 0)
    return entropy, counts



@torch.no_grad()
def make_trajectory(ddpm_model, schedule, beta_tilde, device, n_rows=4):
    """
    Run ancestral sampling and collect intermediate x_i at
    i ∈ {1000, 750, 500, 250, 1}, then save a grid.
    """
    target_steps = {1000, 750, 500, 250, 1}
    B = n_rows

    C, H, W = 1, 28, 28
    x = torch.randn(B, C, H, W, device=device)
    snaps = {1000: x.cpu()}  # initial noise

    from diffusion.posterior import p_sample_step

    for i in range(schedule.L, 0, -1):
        it  = torch.full((B,), i, dtype=torch.long, device=device)
        eps = ddpm_model(x, it)
        x   = p_sample_step(x, it, eps, schedule, beta_tilde)
        if i in target_steps:
            snaps[i] = x.cpu()

    targets_sorted = sorted(target_steps, reverse=True)
    cols = []
    for t in targets_sorted:
        col_imgs = (snaps[t].clamp(-1, 1) + 1) / 2
        cols.append(col_imgs)

    all_imgs = torch.stack(cols, dim=1).view(B * len(targets_sorted), C, H, W)
    grid = make_grid(all_imgs, nrow=len(targets_sorted), padding=2, pad_value=0.5)

    path = os.path.join(OUTPUT_DIR, "trajectory.png")
    fig, ax = plt.subplots(figsize=(len(targets_sorted) * 2.5, n_rows * 2.5))
    ax.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    ax.set_title("Denoising Trajectory  (i = {} → {} → {} → {} → {})".format(
        *targets_sorted), fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Trajectory saved → {path}")


def nearest_neighbor_check(generated_cpu, device, n_gen=8):
    """
    For each of `n_gen` generated images, find the closest real training image
    by L2 pixel-space distance over the entire MNIST training set, and save a side-by-side grid.
    """
    print("Loading full MNIST training set for Nearest Neighbor search ...")
    transform = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    train_ds  = torchvision.datasets.MNIST(DATA_ROOT, train=True,
                                           download=True, transform=transform)
    # Stack all training images into a single CPU tensor
    all_imgs = torch.stack([img for img, _ in train_ds], dim=0)  # (60000, 1, 28, 28)
    # Flatten for distance: (60000, 784)
    all_flat = all_imgs.view(len(all_imgs), -1)

    gen = generated_cpu[:n_gen]  # (n_gen, 1, 28, 28)
    gen_flat = gen.view(n_gen, -1)  # (n_gen, 784)

    print("Computing L2 distances ...")
    # Chunked to avoid OOM
    chunk_size = 10000
    best_idx   = torch.zeros(n_gen, dtype=torch.long)
    best_dist  = torch.full((n_gen,), float("inf"))

    for start in range(0, len(all_flat), chunk_size):
        chunk = all_flat[start:start + chunk_size]          # (C, 784)
        # Squared L2: broadcast (n_gen, 784) vs (C, 784)
        dists = ((gen_flat.unsqueeze(1) - chunk.unsqueeze(0)) ** 2).sum(-1)  # (n_gen, C)
        chunk_min, chunk_argmin = dists.min(dim=1)
        update_mask = chunk_min < best_dist
        best_dist[update_mask] = chunk_min[update_mask]
        best_idx[update_mask]  = chunk_argmin[update_mask] + start

    nn_imgs = all_imgs[best_idx]  # (n_gen, 1, 28, 28) — nearest real images

    # Build 2-row grid: top = generated, bottom = nearest real
    imgs_display = torch.cat([gen, nn_imgs], dim=0)         # (2*n_gen, 1, 28, 28)
    imgs_display = (imgs_display.clamp(-1, 1) + 1) / 2      # → [0, 1]
    grid = make_grid(imgs_display, nrow=n_gen, padding=2, pad_value=0.8)

    path = os.path.join(OUTPUT_DIR, "nearest_neighbors.png")
    fig, ax = plt.subplots(figsize=(n_gen * 2, 4))
    ax.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray", vmin=0, vmax=1)
    ax.set_title("Top: Generated  |  Bottom: Nearest real training image (L2)", fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  NN L2 distances (lower ↔ more similar to a real image):")
    for idx in range(n_gen):
        d = best_dist[idx].item() ** 0.5   # RMSE per-pixel (in [-1,1] scale)
        print(f"    Generated[{idx}] ↔ train[{best_idx[idx].item()}]  RMSE={d:.4f}")

    med = best_dist.sqrt().median().item()
    print(f"  Median NN RMSE = {med:.4f}  "
          f"(MNIST pixel std ≈ 0.31; RMSE >> 0 means no memorization)")
    print(f"  Nearest-neighbor grid saved → {path}")


def main(ckpt_path, n_fake):
    torch.manual_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"N fake samples for FID/KID: {n_fake}\n")

    # Build diffusion
    betas = make_beta_schedule(L, BETA_MIN, BETA_MAX)
    schedule = NoiseSchedule(betas, device=DEVICE)
    beta_tilde = compute_beta_tilde(schedule)

    # Load DDPM model
    ddpm_model = UNet(in_ch=1, base_ch=32, ch_mult=(1, 2, 4), emb_dim=128).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    ddpm_model.load_state_dict(ckpt["model"])
    ddpm_model.eval()
    epoch = ckpt.get("epoch", "?")
    print(f"DDPM checkpoint: epoch {epoch+1}, "
          f"final loss {ckpt.get('loss_history', [None])[-1]:.6f}\n")

    # Train LeNet feature extractor
    print("Step 1: Feature extractor (LeNet)")
    lenet = train_lenet(DEVICE, epochs=5)

    # Real embeddings from test set
    print("Step 2: Embedding real MNIST test images")
    transform  = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    test_ds    = torchvision.datasets.MNIST(DATA_ROOT, train=False,
                                            download=True, transform=transform)
    # Use min(n_fake, len(test_ds)) real images so counts match
    n_real = min(n_fake, len(test_ds))
    real_imgs  = torch.stack([test_ds[i][0] for i in range(n_real)], dim=0)  # (N,1,28,28)
    print(f"  Extracting embeddings for {n_real} real images ...")
    emb_real   = extract_embeddings(lenet, real_imgs)
    print(f"  Real embeddings shape: {emb_real.shape}")

    # Generate fake images with DDPM
    print(f"Step 3: Generating {n_fake} fake images (DDPM, 1000 steps)")
    torch.manual_seed(SEED)
    # Generate in chunks of 256 to avoid MPS OOM
    chunk   = 256
    fake_chunks = []
    with torch.no_grad():
        generated_so_far = 0
        while generated_so_far < n_fake:
            bs = min(chunk, n_fake - generated_so_far)
            x0 = sample_ancestral(
                ddpm_model, schedule, beta_tilde,
                num_samples=bs, device=DEVICE, show_progress=(generated_so_far == 0),
            )
            fake_chunks.append(x0.cpu())
            generated_so_far += bs
            if generated_so_far < n_fake:
                print(f"  {generated_so_far}/{n_fake} generated ...")
    fake_imgs = torch.cat(fake_chunks, dim=0)[:n_fake]  # (N,1,28,28)
    print(f"  Generated shape: {fake_imgs.shape}")

    # Class entropy (diversity check)
    print("Step 3b: Class entropy (diversity check)")
    entropy, counts = compute_class_entropy(lenet, fake_imgs, DEVICE)
    max_entropy = math.log(10)
    print(f"  {'Digit':<8} {'Count':<8} {'Freq':>6}")
    print(f"  {'-'*24}")
    for d, c in enumerate(counts):
        print(f"  {d:<8} {c:<8} {c/n_fake:>5.1%}")
    print(f"  {'-'*24}")
    print(f"  Shannon Entropy H = {entropy:.4f} / {max_entropy:.4f} nats "
          f"({100*entropy/max_entropy:.1f}% of uniform)")

    # Save histogram plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(10), counts, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(10))
    ax.set_xlabel("Predicted digit class")
    ax.set_ylabel("Count")
    ax.set_title(
        f"Generated sample class distribution  "
        f"(H = {entropy:.4f} nats, {100*entropy/max_entropy:.1f}% of uniform)"
    )
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "class_histogram.png"), dpi=150)
    plt.close()
    print(f"  Histogram saved → {OUTPUT_DIR}/class_histogram.png")

    print("  Extracting embeddings for fake images ...")
    emb_fake = extract_embeddings(lenet, fake_imgs)
    print(f"  Fake embeddings shape: {emb_fake.shape}")

    # FID and KID
    print("Step 4: Dataset-FID and Dataset-KID")
    print("  Computing FID (scipy sqrtm on CPU) ...")
    fid = compute_fid(emb_real, emb_fake)

    print("  Computing KID (polynomial MMD, 10 subsets of 1000) ...")
    kid_mean, kid_std = compute_kid(emb_real, emb_fake, subset_size=1000, n_subsets=10)

    print(f"  Dataset-FID = {fid:.4f}")
    print(f"  Dataset-KID = {kid_mean:.6f} ± {kid_std:.6f}")

    # Denoising trajectory
    print("Step 5: Denoising trajectory")
    torch.manual_seed(SEED)
    make_trajectory(ddpm_model, schedule, beta_tilde, DEVICE, n_rows=4)

    # Memorization / nearest-neighbor check
    print("Step 6: Memorization check (NN in pixel space)")
    torch.manual_seed(SEED)
    nearest_neighbor_check(fake_imgs, DEVICE, n_gen=8)

    print(f"  FID  = {fid:.4f}")
    print(f"  KID  = {kid_mean:.6f} ± {kid_std:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",   default="outputs/checkpoint_epoch0055.pt")
    parser.add_argument("--n_fake", type=int, default=2000,
                        help="Number of fake samples for FID/KID (default 2000)")
    args = parser.parse_args()
    main(args.ckpt, args.n_fake)
