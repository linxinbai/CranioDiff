# Lightweight building blocks: LearnableFusion and TinySwinBlock for 3D volumes
from __future__ import annotations
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableFusion(nn.Module):
    """
    Lightweight learnable fusion to replace heuristic SUF (e.g., direct addition).
    - Concatenate (x, emb) along channel dim, project back to x_channels with 1x1x1 conv
    - Depthwise separable conv for light spatial mixing
    - Residual gated add: y = x + gate * delta, gate initialized to 0 for identity start
    """

    def __init__(self, x_channels: int, emb_channels: int):
        super().__init__()
        self.proj = nn.Conv3d(x_channels + emb_channels, x_channels, kernel_size=1, bias=True)
        self.dw = nn.Conv3d(x_channels, x_channels, kernel_size=3, padding=1, groups=x_channels, bias=True)
        self.pw = nn.Conv3d(x_channels, x_channels, kernel_size=1, bias=True)
        self.norm = nn.InstanceNorm3d(x_channels, affine=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        # per-channel gate, start at near-zero so fusion starts as identity
        self.gate = nn.Parameter(torch.zeros(1, x_channels, 1, 1, 1))

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        # ensure spatial sizes match by interpolating emb if needed
        if emb.shape[2:] != x.shape[2:]:
            emb = F.interpolate(emb, size=x.shape[2:], mode="trilinear", align_corners=True)
        z = torch.cat([x, emb], dim=1)
        z = self.proj(z)
        z = self.dw(z)
        z = self.pw(z)
        z = self.norm(z)
        z = self.act(z)
        gate = torch.sigmoid(self.gate)
        return x + gate * z


def _find_num_heads(c: int, max_heads: int = 4) -> int:
    # choose a small number of heads that divides channels
    for h in range(min(max_heads, c), 0, -1):
        if c % h == 0:
            return h
    return 1


def _pad_to_window(x: torch.Tensor, window_size: Tuple[int, int, int]):
    # x: (B,C,D,H,W)
    B, C, D, H, W = x.shape
    wz, wy, wx = window_size
    pad_d = (wz - D % wz) % wz
    pad_h = (wy - H % wy) % wy
    pad_w = (wx - W % wx) % wx
    if pad_d or pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))  # (W_l,W_r,H_l,H_r,D_l,D_r)
    return x, (pad_d, pad_h, pad_w)


def _window_partition_3d(x: torch.Tensor, window_size: Tuple[int, int, int]):
    # x: (B,C,D,H,W) -> (Bn, L, C)
    B, C, D, H, W = x.shape
    wz, wy, wx = window_size
    x = x.permute(0, 2, 3, 4, 1).contiguous()  # (B,D,H,W,C)
    x = x.view(B, D // wz, wz, H // wy, wy, W // wx, wx, C)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()  # (B,nD,nH,nW,wz,wy,wx,C)
    num_windows = (D // wz) * (H // wy) * (W // wx)
    x = x.view(B * num_windows, wz * wy * wx, C)  # (Bn, L, C)
    return x, num_windows, (D, H, W)


def _window_unpartition_3d(tokens: torch.Tensor, num_windows: int, orig_shape: Tuple[int, int, int],
                           window_size: Tuple[int, int, int], B: int, C: int):
    # tokens: (Bn, L, C) -> (B,C,D,H, W)
    D, H, W = orig_shape
    wz, wy, wx = window_size
    nD, nH, nW = D // wz, H // wy, W // wx
    x = tokens.view(B, nD, nH, nW, wz, wy, wx, C)
    x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()  # (B,C,nD,wz,nH,wy,nW,wx)
    x = x.view(B, C, D, H, W)
    return x


class TinySwinBlock(nn.Module):
    """
    A minimal windowed self-attention block for 3D feature maps.
    - Single window partition with fixed window_size
    - MHA + small MLP with LayerNorm and residuals
    Designed to be light and drop-in after a Conv block in the encoder.
    """

    def __init__(self, channels: int, window_size: Tuple[int, int, int] = (2, 4, 4), mlp_ratio: float = 2.0,
                 max_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.window_size = window_size
        num_heads = _find_num_heads(channels, max_heads=max_heads)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,C,D,H,W)
        B, C, D, H, W = x.shape
        wz, wy, wx = self.window_size
        # pad to multiples
        x_pad, pads = _pad_to_window(x, self.window_size)
        Bp, Cp, Dp, Hp, Wp = x_pad.shape
        # windows -> tokens
        tokens, num_windows, orig_shape = _window_partition_3d(x_pad, self.window_size)  # (Bn,L,C)
        # transformer within each window
        t = self.norm1(tokens)
        attn_out, _ = self.attn(t, t, t, need_weights=False)
        tokens = tokens + attn_out
        t2 = self.norm2(tokens)
        tokens = tokens + self.mlp(t2)
        # merge windows
        x_out = _window_unpartition_3d(tokens, num_windows, orig_shape, self.window_size, Bp, Cp)
        # unpad
        pad_d, pad_h, pad_w = pads
        if pad_d or pad_h or pad_w:
            x_out = x_out[:, :, :D, :H, :W]
        return x_out
