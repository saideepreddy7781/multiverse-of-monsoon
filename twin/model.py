"""TwinNet: a local residual CNN with a bounded 'light cone' (receptive field radius 5 cells per daily step)."""
from __future__ import annotations

import torch
from torch import nn


class PixelNorm(nn.Module):
    """LayerNorm over channels at each grid cell. Unlike GroupNorm/BatchNorm it never mixes cells, so it keeps the light cone."""
    def __init__(self, width: int):
        super().__init__()
        self.ln = nn.LayerNorm(width)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate")
        self.norm = PixelNorm(width)
        self.mix = nn.Conv2d(width, width, 1)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.act(self.mix(self.act(self.norm(self.conv(x)))))


class TwinNet(nn.Module):
    def __init__(self, in_ch: int = 29, width: int = 128, n_blocks: int = 3):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, width, 3, padding=1, padding_mode="replicate")
        self.blocks = nn.Sequential(*[_Block(width) for _ in range(n_blocks)])
        self.head = nn.Conv2d(width, 7, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor):
        h = self.head(self.blocks(self.act(self.stem(x))))
        return h[:, :6], h[:, 6:7]
