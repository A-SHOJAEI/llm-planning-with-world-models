"""CNN encoder and decoder for DreamerV3.

* Encoder: Image (B, C, H, W) -> embedding (B, embed_dim)
* Decoder: Model state (B, state_dim) -> reconstructed image (B, C, H, W)

Uses stride-2 convolutions with SiLU activations and LayerNorm.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from .rssm import symlog, symexp


class ConvEncoder(nn.Module):
    """CNN encoder that maps images to embedding vectors.

    Architecture: 4 layers of Conv2d(stride=2) + SiLU + LayerNorm.
    Input 64x64 -> 4x4 feature map -> flatten -> linear -> embed_dim.
    """

    def __init__(
        self,
        in_channels: int = 3,
        depth: int = 48,
        kernels: List[int] = None,
        embed_dim: int = 1024,
        symlog_obs: bool = True,
    ):
        super().__init__()
        self.symlog_obs = symlog_obs

        if kernels is None:
            kernels = [4, 4, 4, 4]

        layers = []
        ch_in = in_channels
        for i, kernel in enumerate(kernels):
            ch_out = depth * (2 ** i)
            layers.extend([
                nn.Conv2d(ch_in, ch_out, kernel, stride=2, padding=kernel // 2 - 1),
                nn.SiLU(inplace=True),
            ])
            ch_in = ch_out

        self.conv = nn.Sequential(*layers)

        # Calculate flattened size: 64 -> 32 -> 16 -> 8 -> 4 with 4 stride-2 layers
        self.flat_dim = ch_out * 4 * 4  # for 64x64 input
        self.fc = nn.Linear(self.flat_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (B, C, H, W) images in [0, 1].

        Returns:
            embed: (B, embed_dim)
        """
        x = obs
        if self.symlog_obs:
            x = symlog(x)

        x = self.conv(x)
        x = x.reshape(x.shape[0], -1)
        x = self.norm(self.fc(x))
        return x


class ConvDecoder(nn.Module):
    """CNN decoder that reconstructs images from model state.

    Architecture: Linear -> reshape -> 4 layers of ConvTranspose2d(stride=2) + SiLU.
    """

    def __init__(
        self,
        state_dim: int,
        out_channels: int = 3,
        depth: int = 48,
        kernels: List[int] = None,
        image_size: int = 64,
    ):
        super().__init__()
        self.image_size = image_size

        if kernels is None:
            kernels = [4, 4, 4, 4]

        n_layers = len(kernels)
        ch_last = depth * (2 ** (n_layers - 1))
        self.fc = nn.Linear(state_dim, ch_last * 4 * 4)
        self.reshape_channels = ch_last

        layers = []
        for i in reversed(range(n_layers)):
            ch_in = depth * (2 ** i)
            ch_out = depth * (2 ** (i - 1)) if i > 0 else out_channels
            if i > 0:
                layers.extend([
                    nn.ConvTranspose2d(ch_in, ch_out, kernels[i], stride=2,
                                       padding=kernels[i] // 2 - 1),
                    nn.SiLU(inplace=True),
                ])
            else:
                layers.append(
                    nn.ConvTranspose2d(ch_in, ch_out, kernels[i], stride=2,
                                       padding=kernels[i] // 2 - 1)
                )

        self.deconv = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (B, state_dim) model state features.

        Returns:
            recon: (B, C, H, W) reconstructed image.
        """
        x = self.fc(state)
        x = x.reshape(-1, self.reshape_channels, 4, 4)
        x = self.deconv(x)

        # Crop/pad to target size if needed
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=self.image_size, mode="bilinear", align_corners=False)

        return x


class MLPHead(nn.Module):
    """Simple MLP head for predicting scalar values (reward, continue)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dim: int = 512,
        num_layers: int = 4,
        dist: str = "symlog",
    ):
        super().__init__()
        self.dist_type = dist

        layers = []
        for i in range(num_layers):
            d_in = input_dim if i == 0 else hidden_dim
            layers.extend([
                nn.Linear(d_in, hidden_dim),
                nn.SiLU(inplace=True),
                nn.LayerNorm(hidden_dim),
            ])
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = self.forward(x).squeeze(-1)
        if self.dist_type == "symlog":
            target = symlog(target)
        return F.mse_loss(pred, target)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        pred = self.forward(x).squeeze(-1)
        if self.dist_type == "symlog":
            pred = symexp(pred)
        return pred
