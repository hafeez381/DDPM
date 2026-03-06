"""
verify_data.py
==============
Loads MNIST with the [-1, 1] transform, confirms tensor shapes and value
ranges, then saves a grid of real images to outputs/real_images.png.
"""

import os
import torch
import torchvision
import torchvision.transforms as T
from torchvision.utils import make_grid
import matplotlib.pyplot as plt


# Configuration
BATCH_SIZE = 64
DATA_ROOT = "./data"
OUTPUT_DIR = "./outputs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "real_images.png")
SEED = 42


def build_dataloader(batch_size, data_root):
    """
    Build the MNIST DataLoader with the [-1, 1] normalisation transform.

    Transform pipeline
    ------------------
    1. ToTensor()     : PIL Image (28, 28) in [0, 255] → float32 tensor (1, 28, 28) in [0, 1]
    2. Normalize((0.5,), (0.5,)) : x ↦ (x - 0.5) / 0.5  → maps [0, 1] to [-1, 1]
       The normalisation formula is: output[c] = (input[c] - mean[c]) / std[c]
       With mean=0.5, std=0.5:  output = (input - 0.5) / 0.5 = 2*input - 1 ∈ [-1, 1]

    Parameters
    ----------
    batch_size : int — Number of images per batch.
    data_root  : str — Path where MNIST will be downloaded.

    Returns
    -------
    loader : torch.utils.data.DataLoader — Yields (images, labels) tuples.
        images shape : (B, 1, 28, 28), float32, values in [-1, 1]
        labels shape : (B,), int64
    """
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=(0.5,), std=(0.5,)),
    ])

    dataset = torchvision.datasets.MNIST(
        root=data_root,
        train=True,
        download=True,
        transform=transform,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    return loader


def save_real_image_grid(images, path, nrow=8):
    """
    Rescale images from [-1, 1] to [0, 1] and save as a PNG grid.

    Parameters
    ----------
    images : torch.Tensor, shape (N, 1, 28, 28) — Images in [-1, 1].
    path   : str  — Output file path.
    nrow   : int  — Images per row in the grid.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Rescale from [-1, 1] → [0, 1] for display purposes
    images_display = (images + 1.0) / 2.0
    images_display = images_display.clamp(0.0, 1.0)

    grid = make_grid(images_display, nrow=nrow, padding=2)  # (3, H', W') or (1, H', W')
    grid_np = grid.permute(1, 2, 0).numpy()  # (H', W', C)

    plt.figure(figsize=(10, 10))
    plt.imshow(grid_np.squeeze(), cmap="gray")  # squeeze handles C=1 grayscale
    plt.axis("off")
    plt.title("MNIST Real Images (training set, [-1, 1] normalised)", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Grid saved  → {path}")


def run_sanity_check(loader):
    """
    Fetch one batch and print shape/dtype/range diagnostics.

    Parameters
    ----------
    loader : DataLoader — MNIST loader returning (images, labels).
    """
    images, labels = next(iter(loader))


    print(f"Batch shape : {images.shape}") # torch.Size([64, 1, 28, 28])
    print(f"dtype       : {images.dtype}") # torch.float32
    print(f"min value   : {images.min().item():.4f}")
    print(f"max value   : {images.max().item():.4f}")
    print(f"mean        : {images.mean().item():.4f}")
    print(f"std         : {images.std().item():.4f}")

    # Strict range assertions — data scaling constraint #1
    assert images.min() >= -1.0 - 1e-4, f"Min value {images.min()} violates lower bound -1.0"
    assert images.max() <=  1.0 + 1e-4, f"Max value {images.max()} violates upper bound  1.0"
    print("\n✓ All range assertions passed: data is in [-1, 1]")

    return images


if __name__ == "__main__":
    torch.manual_seed(SEED)

    loader = build_dataloader(BATCH_SIZE, DATA_ROOT)
    images = run_sanity_check(loader)
    save_real_image_grid(images, OUTPUT_FILE, nrow=8)
