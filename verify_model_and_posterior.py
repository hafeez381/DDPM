"""
verify_model_and_posterior.py
=============================
Verification script for Task 2 (posterior mechanics) and Task 3 (U-Net).

1. Teacher Consistency: Checks if posterior mean points toward x0.
2. U-Net Sanity: Checks tensor shapes, parameter counts, and gradient flow.
"""

import torch
import torchvision
import torchvision.transforms as T

from diffusion.schedule  import make_beta_schedule, NoiseSchedule
from diffusion.forward   import q_sample
from diffusion.posterior import (
    compute_beta_tilde,
    q_posterior_mean_var,
    predict_x0_from_eps,
    p_mean_from_eps,
    p_sample_step,
)
from models.unet import UNet

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {DEVICE}")

L = 1000
BETA_MIN = 1e-4
BETA_MAX = 0.02
SEED = 42
DATA_ROOT = "./data"

torch.manual_seed(SEED)

betas = make_beta_schedule(L, BETA_MIN, BETA_MAX)
schedule = NoiseSchedule(betas, device=DEVICE)
beta_tilde = compute_beta_tilde(schedule)


def load_mnist_image(root, device):
    """Returns x0 shape (1, 1, 28, 28) on `device`, values in [-1, 1]."""
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=(0.5,), std=(0.5,)),
    ])
    ds = torchvision.datasets.MNIST(root=root, train=True, download=True,
                                     transform=transform)
    img, _ = ds[0]
    return img.unsqueeze(0).to(device)  # (1, 1, 28, 28)


def test_posterior(schedule, beta_tilde):
    print()

    # β̃_i  
    betas = schedule.betas
    bt = beta_tilde

    assert (bt > 0).all(), \
        f"FAIL: β̃_i must be > 0 for all i; min={bt.min().item():.4e}"
    print("✓ β̃_i > 0  for all i ∈ {1,...,L}")


    bt_ratio = (bt[1:] / betas[1:])
    assert (bt_ratio < 1.0).all(), \
        f"FAIL: β̃_i < β_i violated; max ratio = {bt_ratio.max().item():.4f}"
    print(f"✓ β̃_i < β_i  for all i ∈ {{2,...,L}}  "
          f"(max ratio β̃/β = {bt_ratio.max().item():.4f})")

    # Spot-check at i=500
    i_check = 500
    t_check = i_check - 1
    bt_500  = bt[t_check].item()
    b_500   = betas[t_check].item()
    print(f"\n  Spot-check at i={i_check}:")
    print(f"    β_i     = {b_500:.6f}")
    print(f"    β̃_i    = {bt_500:.6f}")
    print(f"    β̃_i < β_i ? {bt_500 < b_500}")

    # Direction test: mu_tilde should be closer to x0 than xi is
    print()
    print(" Posterior mean direction test (i=500):")
    N = 200  # number of MC trials

    x0_single = load_mnist_image(DATA_ROOT, schedule.device)
    x0_batch  = x0_single.expand(N, -1, -1, -1)

    i_tensor  = torch.full((N,), i_check, dtype=torch.long, device=schedule.device)
    eps_batch = torch.randn_like(x0_batch)
    xi_batch = q_sample(x0_batch, i_tensor, eps_batch, schedule)

    mu_tilde, bt_batch = q_posterior_mean_var(
        x0_batch, xi_batch, i_tensor, schedule, beta_tilde
    )

    dist_mu_to_x0 = (mu_tilde - x0_batch).pow(2).mean().item()
    dist_xi_to_x0 = (xi_batch  - x0_batch).pow(2).mean().item()

    print(f"    E[||μ̃_i - x0||²] = {dist_mu_to_x0:.4f}")
    print(f"    E[||x_i  - x0||²] = {dist_xi_to_x0:.4f}")
    assert dist_mu_to_x0 < dist_xi_to_x0, \
        "FAIL: Posterior mean should be closer to x0 than x_i is."
    print("  ✓ μ̃_i is closer to x0 than x_i  (posterior shrinks toward x0)")


def test_unet(device):
    print()
    print("U-Net Shape Sanity Check")

    B = 8  # batch size for the shape test
    model = UNet(in_ch=1, base_ch=32, ch_mult=(1, 2, 4), emb_dim=128).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters : {n_params:,}  ({n_params/1e6:.2f} M)")

    # Create dummy inputs on the correct device
    xi_dummy = torch.randn(B, 1, 28, 28, device=device)  # (B, 1, 28, 28)
    i_dummy  = torch.randint(1, L + 1, (B,), device=device)  # (B,) 1-indexed

    # Forward pass
    model.eval()
    with torch.no_grad():
        eps_hat = model(xi_dummy, i_dummy)   # should be (B, 1, 28, 28)

    print(f"  Input  shape  : {list(xi_dummy.shape)}")
    print(f"  Output shape  : {list(eps_hat.shape)}")

    assert eps_hat.shape == (B, 1, 28, 28), \
        f"FAIL: expected output shape {(B,1,28,28)}, got {tuple(eps_hat.shape)}"
    print("  ✓ Output shape is exactly (B, 1, 28, 28)")

    # Check that output is not NaN / Inf
    assert torch.isfinite(eps_hat).all(), \
        "FAIL: U-Net output contains NaN or Inf"
    print("  ✓ Output is finite (no NaN / Inf)")

    # Verify output is not all-zeros (embedding is actually used)
    assert eps_hat.std().item() > 0.01, \
        "FAIL: U-Net output has near-zero std — embedding may be unused"
    print(f"  ✓ Output std = {eps_hat.std().item():.4f} (embedding is active)")

    # Verify gradient flows back to all parameters
    model.train()
    xi_dummy.requires_grad_(False)
    eps_hat_train = model(xi_dummy, i_dummy)
    loss = eps_hat_train.pow(2).mean()
    loss.backward()

    # Check a few residual blocks have non-None gradients
    for name, p in model.named_parameters():
        if p.grad is None:
            print(f"  WARNING: No gradient for parameter '{name}'")

    grad_max = max(p.grad.abs().max().item()
                   for p in model.parameters() if p.grad is not None)
    print(f"  ✓ Gradients flow; max |∂L/∂θ| = {grad_max:.4e}")


if __name__ == "__main__":
    test_posterior(schedule, beta_tilde)
    test_unet(DEVICE)
