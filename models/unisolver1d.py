# models/unisolver1d.py
# Unisolver-like Next-step predictor for 1D Burgers
# Interface-aligned with FNO:
#   Unisolver1D(in_channels=..., out_channels=..., **model_cfg)

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class MultiheadSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x):
        out, _ = self.mha(x, x, x, need_weights=False)
        return out


class AdaLNGatedBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
        cond_dim: int,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.attn = MultiheadSelfAttention(dim, heads, dropout)
        self.ff = FeedForward(dim, int(dim * mlp_ratio), dropout)

        self.mod_field = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * dim),
        )
        self.mod_global = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * dim),
        )

        nn.init.zeros_(self.mod_field[-1].weight)
        nn.init.zeros_(self.mod_field[-1].bias)
        nn.init.zeros_(self.mod_global[-1].weight)
        nn.init.zeros_(self.mod_global[-1].bias)

    def forward(self, x, field_cond, global_cond):
        B, N, D = x.shape

        if global_cond.dim() == 2:
            global_cond = global_cond[:, None, :].expand(B, N, -1)

        m = self.mod_field(field_cond) + self.mod_global(global_cond)
        (
            shift_msa, scale_msa, gate_msa,
            shift_mlp, scale_mlp, gate_mlp
        ) = torch.chunk(m, 6, dim=-1)

        x1 = _modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + torch.sigmoid(gate_msa) * self.attn(x1)

        x2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + torch.sigmoid(gate_mlp) * self.ff(x2)

        return x


class Unisolver1D(nn.Module):
    """
    Interface-compatible Unisolver-like model for 1D next-step prediction.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        patch_size: int = 16,
        dim: int = 128,
        depth: int = 4,
        heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        cond_dim: int = 128,
        eq_vocab: int = 8,
        bc_vocab: int = 8,
        use_nu: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size

        # Patch embedding
        self.patch_proj = nn.Linear(patch_size * in_channels, dim)
        self.field_cond_proj = nn.Linear(patch_size * in_channels, cond_dim)

        # Global condition embeddings
        self.eq_embed = nn.Embedding(eq_vocab, cond_dim)
        self.bc_embed = nn.Embedding(bc_vocab, cond_dim)

        self.use_nu = use_nu
        if use_nu:
            self.nu_mlp = nn.Sequential(
                nn.Linear(1, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            AdaLNGatedBlock(
                dim=dim,
                heads=heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                cond_dim=cond_dim,
            )
            for _ in range(depth)
        ])

        # Output head
        self.out_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, patch_size * out_channels),
        )

        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    @staticmethod
    def _pad(x, ps):
        B, X, C = x.shape
        r = X % ps
        if r == 0:
            return x, 0
        pad = ps - r
        return F.pad(x, (0, 0, 0, pad)), pad

    def _build_global_cond(self, x, cond):
        B = x.shape[0]
        device = x.device

        cond = cond or {}
        eq_id = cond.get("eq_id", torch.zeros(B, dtype=torch.long, device=device))
        bc_type = cond.get("bc_type", torch.zeros(B, dtype=torch.long, device=device))

        g = self.eq_embed(eq_id) + self.bc_embed(bc_type)

        if self.use_nu:
            nu = cond.get("nu", torch.full((B,), 0.001, device=device))
            g = g + self.nu_mlp(nu[:, None])

        return g

    def forward(self, x: torch.Tensor, cond: Optional[Dict[str, Any]] = None):
        B, X, C = x.shape
        ps = self.patch_size

        x_pad, pad = self._pad(x, ps)
        Xp = x_pad.shape[1]
        Np = Xp // ps

        tokens = x_pad.reshape(B, Np, ps * C)

        h = self.patch_proj(tokens)
        field_cond = self.field_cond_proj(tokens)
        global_cond = self._build_global_cond(x, cond)

        for blk in self.blocks:
            h = blk(h, field_cond, global_cond)

        out = self.out_proj(h).reshape(B, Xp, self.out_channels)
        if pad > 0:
            out = out[:, :X, :]

        return out
