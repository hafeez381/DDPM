"""
models/unet.py
==============
Small U-Net architecture for DDPM on MNIST (28x28 grayscale images).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimestepEmbedding(nn.Module):
    """
    Sinusoidal position embedding for diffusion timesteps.

    Computes the same fixed sinusoidal embedding as in the original
    Transformer / DDPM paper:
        e(i)_{2k}   = sin(i / 10000^{2k/d})
        e(i)_{2k+1} = cos(i / 10000^{2k/d})

    where d = emb_dim and i is the (1-indexed) timestep.
    """

    def __init__(self, emb_dim: int):
        super().__init__()
        assert emb_dim % 2 == 0, f"emb_dim must be even; got {emb_dim}"
        self.emb_dim = emb_dim

    def forward(self, i):
        """
        Parameters
        ----------
        i : torch.Tensor, shape (B,)- 1-indexed timesteps.

        Returns
        -------
        emb : torch.Tensor, shape (B, emb_dim) - sinusoidal embeddings.
        """
        device = i.device
        half   = self.emb_dim // 2

        # Frequencies: 1 / 10000^{2k/d}  for k = 0..half-1
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device) / (half - 1)
        )

        # Outer product: (B, 1) * (1, half) → (B, half)
        args = i.float().unsqueeze(1) * freqs.unsqueeze(0)

        # Concatenate sin and cos halves
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class TimestepMLP(nn.Module):
    """
    Two-layer MLP that projects sinusoidal embeddings to a target channel dim.

    Architecture:  emb_dim → 4·emb_dim → out_dim
    Activation: SiLU (same as the residual blocks)

    Parameters
    ----------
    emb_dim : int — Input sinusoidal embedding dimension, (B, emb_dim)
    out_dim : int — Output dimension (= channel count of the target layer), (B, out_dim)
    """

    def __init__(self, emb_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.SiLU(),
            nn.Linear(4 * emb_dim, out_dim),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb)


class ResBlock(nn.Module):
    """
    U-Net residual block with GroupNorm, SiLU, and timestep embedding injection.

    Parameters
    ----------
    in_ch : int
    out_ch : int
    emb_dim : int — Sinusoidal embedding dimension (from TimestepMLP output).
    """

    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        num_groups = min(8, out_ch)

        # First norm + conv
        self.norm1 = nn.GroupNorm(num_groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        # Timestep embedding projection: emb_dim → out_ch (used as bias)
        self.time_proj = nn.Linear(emb_dim, out_ch)

        # Second norm + conv
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        # Shortcut connection
        self.shortcut = (
            nn.Identity() if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

        self.act = nn.SiLU()

    def forward(self, x, temb):
        """
        Parameters
        ----------
        x : torch.Tensor, shape (B, in_ch, H, W)
        temb : torch.Tensor, shape (B, emb_dim) — projected timestep embedding.

        Returns
        -------
        out  : torch.Tensor, shape (B, out_ch, H, W)
        """
        h = self.act(self.norm1(x))
        h = self.conv1(h)

        # Inject timestep bias to every pixel: project emb → out_ch, reshape for broadcasting
        # temb_proj: (B, out_ch) → (B, out_ch, 1, 1)
        temb_proj = self.time_proj(temb).view(-1, h.shape[1], 1, 1)
        h = h + temb_proj  # timestep conditioning

        h = self.act(self.norm2(h))
        h = self.conv2(h)

        return h + self.shortcut(x)  # residual connection


class Downsample(nn.Module):
    """Learned 2× spatial downsampling via strided Conv2d (no pooling)."""
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """
    2× spatial upsampling: bilinear interpolation followed by Conv2d.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(x)


class UNet(nn.Module):
    """
    Small U-Net for DDPM noise prediction on MNIST 28×28 grayscale images.
Predicts the noise (ε) added to an image at a specific timestep (i).

    Architecture Flow:
      ┌─ Input: Image (1x28x28) + Timestep (i)
      │
      ├─ [Stem] Initial Conv: Moves from 1 channel to 32 channels.
      │
      ├─ Encoder: Shrinks image size while increasing detail (channels).
      │    Level 0: 28x28 (32ch)  → Save as skip_0 → Downsample to 14x14
      │    Level 1: 14x14 (64ch)  → Save as skip_1 → Downsample to 7x7
      │    Level 2: 7x7   (128ch) → Deepest features
      │
      ├─ Bottleneck: Processes the smallest 7x7 image map.
      │
      └─ Decoder: Regrows image to 28x28 by merging with saved Encoder 'skips'.
           Upsample to 14x14 + Merge(skip_1) → ResBlock (64ch)
           Upsample to 28x28 + Merge(skip_0) → ResBlock (32ch)
           Output Head: Final Conv reduces 32 channels back to 1 (the predicted noise).

    Parameters
    ----------
    in_ch      : int — Input image channels (1 for MNIST grayscale).
    base_ch    : int — Channels at the first level (default 32).
    ch_mult    : tuple — Channel multipliers for each level (default (1,2,4)).
    emb_dim    : int — Sinusoidal embedding dimension (default 128).
    """

    def __init__(
        self,
        in_ch = 1,
        base_ch = 32,
        ch_mult = (1, 2, 4),
        emb_dim = 128,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        # Channel counts per level: [32, 64, 128]
        chs = [base_ch * m for m in ch_mult]

        # Timestep embedding pipeline
        self.time_embed  = SinusoidalTimestepEmbedding(emb_dim)
        # Project sinusoidal embedding into the space expected by ResBlock.time_proj
        # ResBlock.time_proj is Linear(emb_dim, out_ch), so emb fed to ResBlock = emb_dim
        # We use a shared 2-layer MLP to pre-project: emb_dim → 4·emb_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.SiLU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

        # Stem
        # Maps raw image (in_ch=1) → first channel count (chs[0]=32)
        self.stem = nn.Conv2d(in_ch, chs[0], kernel_size=3, padding=1)

        # Encoder Shrinks the image (28 -> 14 -> 7) while increasing channels
        self.enc0 = ResBlock(chs[0], chs[0], emb_dim)
        self.down0 = Downsample(chs[0])
        self.enc1 = ResBlock(chs[0], chs[1], emb_dim)
        self.down1 = Downsample(chs[1])
        self.enc2 = ResBlock(chs[1], chs[2], emb_dim)

        # Bottleneck
        self.bottleneck = ResBlock(chs[2], chs[2], emb_dim)

        # Decoder: Regrows the image (7 -> 14 -> 28) and merges with Encoder 'skips'
        self.up2   = Upsample(chs[2])
        self.dec2  = ResBlock(chs[2] + chs[1], chs[1], emb_dim)
        self.up1   = Upsample(chs[1])
        self.dec1  = ResBlock(chs[1] + chs[0], chs[0], emb_dim)

        # Output head
        self.out_norm = nn.GroupNorm(min(8, chs[0]), chs[0])
        self.out_act  = nn.SiLU()
        self.out_conv = nn.Conv2d(chs[0], in_ch, kernel_size=1)

    def forward(self, xi: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        """
        Predict noise ε̂ = ε_θ(x_i, i).

        Parameters
        ----------
        xi : torch.Tensor, shape (B, 1, 28, 28) — noised images.
        i  : torch.Tensor, shape (B,), dtype long — 1-indexed timesteps.

        Returns
        -------
        eps_hat : torch.Tensor, shape (B, 1, 28, 28) — predicted noise.
        """
        # Timestep embedding
        temb = self.time_embed(i)
        temb = self.time_mlp(temb)

        # Stem
        h = self.stem(xi)

        # Encoder
        h0 = self.enc0(h, temb)
        h = self.down0(h0)

        h1 = self.enc1(h, temb)
        h = self.down1(h1)

        h = self.enc2(h, temb)

        # Bottleneck
        h = self.bottleneck(h, temb)

        # Decoder and concat
        h = self.up2(h)
        h = torch.cat([h, h1], dim=1)
        h = self.dec2(h, temb)
        h = self.up1(h)
        h = torch.cat([h, h0], dim=1)
        h = self.dec1(h, temb)

        # Output head
        h = self.out_act(self.out_norm(h))
        eps_hat = self.out_conv(h)

        return eps_hat
