# models/unisolver1d_v1.py
# v1 Unisolver1D：统一 cond schema，支持 domain/point/eq_embed 条件与子空间解耦。

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cond import ensure_cond_defaults, validate_cond_dict


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def _modulate_inr(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # key_padding_mask: (B, N) True means "ignore" in PyTorch MHA; we will pass inverted if needed
        out, _ = self.mha(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        return out


class ConditionConsolidator(nn.Module):
    """
    Consolidate domain-wise deep conditions into a single tensor:
      global_cond: (B, cond_dim)

    Sources:
      - eq_id embedding
      - bc_type embedding
      - domain vector (B, Dd) -> MLP -> cond_dim
      - optional eq_embed (B, Deq) -> MLP -> cond_dim  (simulated "LLM embedding")
    """
    def __init__(
        self,
        *,
        cond_dim: int,
        eq_vocab: int,
        bc_vocab: int,
        domain_dim: int,
        eq_embed_dim: int = 0,
        use_domain_mask: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.eq_embed = nn.Embedding(eq_vocab, cond_dim)
        self.bc_embed = nn.Embedding(bc_vocab, cond_dim)
        self.use_domain_mask = bool(use_domain_mask)

        # Domain params encoder
        domain_in_dim = domain_dim * (2 if self.use_domain_mask else 1)
        self.domain_mlp = nn.Sequential(
            nn.Linear(domain_in_dim, cond_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(cond_dim, cond_dim),
        )

        self.has_eq_embed = eq_embed_dim > 0
        if self.has_eq_embed:
            self.eq_embed_mlp = nn.Sequential(
                nn.Linear(eq_embed_dim, cond_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(cond_dim, cond_dim),
            )

        # (Optional) stabilize early training
        nn.init.zeros_(self.domain_mlp[-1].weight)
        nn.init.zeros_(self.domain_mlp[-1].bias)
        if self.has_eq_embed:
            nn.init.zeros_(self.eq_embed_mlp[-1].weight)
            nn.init.zeros_(self.eq_embed_mlp[-1].bias)

    def forward(self, cond: Dict[str, Any]) -> torch.Tensor:
        eq_id = cond["eq_id"]      # (B,)
        bc_type = cond["bc_type"]  # (B,)
        domain = cond["domain"]    # (B, Dd)
        if self.use_domain_mask and ("domain_mask" in cond) and (cond["domain_mask"] is not None):
            domain = torch.cat([domain, cond["domain_mask"]], dim=-1)

        g = self.eq_embed(eq_id) + self.bc_embed(bc_type) + self.domain_mlp(domain)

        if self.has_eq_embed and ("eq_embed" in cond):
            eq_embed = cond["eq_embed"]
            if eq_embed is not None and (not torch.is_tensor(eq_embed) or eq_embed.numel() > 0):
                g = g + self.eq_embed_mlp(eq_embed)

        return g  # (B, cond_dim)


class PointPatchify(nn.Module):
    """
    Patchify point-wise components on a 1D grid and project to cond_dim.

    Input options:
      A) grid-aligned point field: (B, X, Dp)  -> patchify -> (B, Np, ps*Dp) -> proj -> (B, Np, cond_dim)
      B) already patchified:       (B, Np, ps*Dp)          -> proj -> (B, Np, cond_dim)
      C) token-aligned cond_dim:   (B, Np, cond_dim)       -> return as-is (no proj)

    We detect by last dimension and shape.
    """
    def __init__(self, *, patch_size: int, point_dim: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.patch_size = patch_size
        self.point_dim = point_dim
        self.cond_dim = cond_dim

        # Project patchified point features -> cond_dim
        self.proj = nn.Sequential(
            nn.Linear(patch_size * point_dim, cond_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(cond_dim, cond_dim),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    @staticmethod
    def _pad_1d(x: torch.Tensor, ps: int) -> Tuple[torch.Tensor, int]:
        # x: (B, X, C)
        B, X, C = x.shape
        r = X % ps
        if r == 0:
            return x, 0
        pad = ps - r
        return F.pad(x, (0, 0, 0, pad)), pad

    def forward(self, point: torch.Tensor, *, num_patches: int, pad_x: int) -> torch.Tensor:
        """
        point can be:
          - (B, X, Dp) or (B, Np, ps*Dp) or (B, Np, cond_dim)
        """
        if point.ndim != 3:
            raise ValueError(f"cond['point'] must be 3D, got {point.shape}")

        B = point.shape[0]

        # Case C: already cond_dim tokens
        if point.shape[1] == num_patches and point.shape[2] == self.cond_dim:
            return point

        # Case B: already patchified with ps*Dp
        if point.shape[1] == num_patches and point.shape[2] == self.patch_size * self.point_dim:
            return self.proj(point)

        # Case A: grid-aligned (B, X, Dp)
        # We need to pad to match x padding (pad_x), then patchify
        if point.shape[2] != self.point_dim:
            raise ValueError(
                f"Point field channel mismatch: expected Dp={self.point_dim}, got {point.shape[2]}"
            )

        # Pad point grid to same Xp used by observation
        if pad_x > 0:
            point = F.pad(point, (0, 0, 0, pad_x))  # pad along X dimension

        # Now patchify
        _, Xp, Dp = point.shape
        ps = self.patch_size
        if Xp // ps != num_patches:
            raise ValueError("Point patchify mismatch with observation patching.")

        pt_tokens = point.reshape(B, num_patches, ps * Dp)
        return self.proj(pt_tokens)  # (B, Np, cond_dim)


class AdaLNGatedDecoupledBlock(nn.Module):
    """
    Transformer block with subspace decoupling:
      - hidden dim D is split into D_dom + D_pt
      - domain modulation applies to dom subspace only (driven by global_cond)
      - point modulation applies to point subspace only (driven by point_cond tokens)
    """
    def __init__(
        self,
        *,
        dim: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
        cond_dim: int,
        dom_frac: float = 0.5,
    ):
        super().__init__()
        assert 0.0 < dom_frac < 1.0
        self.dim = dim
        self.dom_dim = int(round(dim * dom_frac))
        self.pt_dim = dim - self.dom_dim

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.attn = MultiheadSelfAttention(dim, heads, dropout)
        self.ff = FeedForward(dim, int(dim * mlp_ratio), dropout)

        # Two independent AdaLN modulation nets:
        # Produce (shift, scale, gate) for MSA and MLP each -> total 6*subdim
        self.mod_dom = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * self.dom_dim),
        )
        self.mod_pt = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * self.pt_dim),
        )

        nn.init.zeros_(self.mod_dom[-1].weight)
        nn.init.zeros_(self.mod_dom[-1].bias)
        nn.init.zeros_(self.mod_pt[-1].weight)
        nn.init.zeros_(self.mod_pt[-1].bias)

    def _apply_decoupled_mod(
        self,
        x: torch.Tensor,                 # (B, N, D)
        global_cond: torch.Tensor,        # (B, cond_dim)
        point_cond: Optional[torch.Tensor] = None,  # (B, N, cond_dim) or None
        which: str = "msa",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return:
          x_mod: modulated x (B, N, D)
          gate:  gate vector (B, N, D) (sigmoid already applied)
        """
        B, N, D = x.shape

        # expand global_cond to tokens
        g = global_cond[:, None, :].expand(B, N, -1)

        # If no point_cond, treat it as zeros (no point modulation)
        if point_cond is None:
            point_cond = torch.zeros((B, N, g.shape[-1]), device=x.device, dtype=x.dtype)

        # Split x into dom/pt
        x_dom, x_pt = x[:, :, :self.dom_dim], x[:, :, self.dom_dim:]

        # Mod params
        dom_params = self.mod_dom(g)              # (B, N, 6*dom_dim)
        pt_params = self.mod_pt(point_cond)       # (B, N, 6*pt_dim)

        dom_chunks = torch.chunk(dom_params, 6, dim=-1)
        pt_chunks = torch.chunk(pt_params, 6, dim=-1)

        if which == "msa":
            shift_dom, scale_dom, gate_dom = dom_chunks[0], dom_chunks[1], dom_chunks[2]
            shift_pt,  scale_pt,  gate_pt  = pt_chunks[0],  pt_chunks[1],  pt_chunks[2]
        elif which == "mlp":
            shift_dom, scale_dom, gate_dom = dom_chunks[3], dom_chunks[4], dom_chunks[5]
            shift_pt,  scale_pt,  gate_pt  = pt_chunks[3],  pt_chunks[4],  pt_chunks[5]
        else:
            raise ValueError("which must be 'msa' or 'mlp'")

        x_dom_m = _modulate(x_dom, shift_dom, scale_dom)
        x_pt_m = _modulate(x_pt, shift_pt, scale_pt)
        x_mod = torch.cat([x_dom_m, x_pt_m], dim=-1)

        gate = torch.cat([gate_dom, gate_pt], dim=-1)
        return x_mod, gate

    def forward(
        self,
        x: torch.Tensor,                             # (B, N, D)
        *,
        global_cond: torch.Tensor,                    # (B, cond_dim)
        point_cond: Optional[torch.Tensor] = None,    # (B, N, cond_dim)
        key_padding_mask: Optional[torch.Tensor] = None,  # (B, N) True=ignore (PyTorch MHA convention)
    ) -> torch.Tensor:
        # MSA
        n1 = self.norm1(x)
        n1_mod, gate_msa = self._apply_decoupled_mod(n1, global_cond, point_cond, which="msa")
        x = x + gate_msa * self.attn(n1_mod, key_padding_mask=key_padding_mask)

        # MLP
        n2 = self.norm2(x)
        n2_mod, gate_mlp = self._apply_decoupled_mod(n2, global_cond, point_cond, which="mlp")
        x = x + gate_mlp * self.ff(n2_mod)

        return x


class AdaLNGatedBlockCombined(nn.Module):
    """
    Transformer block without subspace decoupling.
    Global and point conditions are merged to modulate the full hidden state.
    """
    def __init__(
        self,
        *,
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

        self.mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * dim),
        )

        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def _apply_mod(
        self,
        x: torch.Tensor,                 # (B, N, D)
        global_cond: torch.Tensor,        # (B, cond_dim)
        point_cond: Optional[torch.Tensor] = None,  # (B, N, cond_dim) or None
        which: str = "msa",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape

        g = global_cond[:, None, :].expand(B, N, -1)
        if point_cond is None:
            cond = g
        else:
            cond = g + point_cond

        params = self.mod(cond)
        chunks = torch.chunk(params, 6, dim=-1)
        if which == "msa":
            shift, scale, gate = chunks[0], chunks[1], chunks[2]
        elif which == "mlp":
            shift, scale, gate = chunks[3], chunks[4], chunks[5]
        else:
            raise ValueError("which must be 'msa' or 'mlp'")

        x_mod = _modulate(x, shift, scale)
        return x_mod, gate

    def forward(
        self,
        x: torch.Tensor,                             # (B, N, D)
        *,
        global_cond: torch.Tensor,                    # (B, cond_dim)
        point_cond: Optional[torch.Tensor] = None,    # (B, N, cond_dim)
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n1 = self.norm1(x)
        n1_mod, gate_msa = self._apply_mod(n1, global_cond, point_cond, which="msa")
        x = x + gate_msa * self.attn(n1_mod, key_padding_mask=key_padding_mask)

        n2 = self.norm2(x)
        n2_mod, gate_mlp = self._apply_mod(n2, global_cond, point_cond, which="mlp")
        x = x + gate_mlp * self.ff(n2_mod)

        return x


class Unisolver1D(nn.Module):
    """
    Unisolver-like PDE-conditional Transformer for 1D next-step prediction.

    Inputs:
      x:    (B, X, in_channels)   (e.g., [u, grid])
      cond: dict following cond.py schema (required keys: eq_id, bc_type, domain)

    Output:
      y:    (B, X, out_channels)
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
        # conditioning dimensions
        cond_dim: int = 128,
        eq_vocab: int = 16,
        bc_vocab: int = 16,
        domain_dim: int = 1,
        point_dim: int = 0,          # if you plan point-wise fields, set >0
        eq_embed_dim: int = 0,       # simulated "LLM embedding" dim (optional)
        dom_frac: float = 0.5,
        decouple_cond: bool = True,
        use_domain_mask: bool = False,
        # reference positional encoding
        use_ref_pos: bool = False,
        ref_points: int = 8,
        # decoding mode
        decode_mode: str = "grid",  # grid | inr
        inr_depth: int = 8,
        inr_dim: Optional[int] = None,
        inr_coord_dim: int = 2,
        inr_code_mode: str = "weighted",  # mean | weighted
        validate_cond: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.dim = dim
        self.depth = depth
        self.validate_cond = validate_cond
        self.use_ref_pos = bool(use_ref_pos)
        self.ref_points = int(ref_points)
        self._ref_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        self.decode_mode = str(decode_mode)
        self.inr_depth = int(inr_depth)
        self.inr_coord_dim = int(inr_coord_dim)
        self.inr_code_mode = str(inr_code_mode)

        # Patch embedding for observation
        patch_in_channels = in_channels + (self.ref_points if self.use_ref_pos else 0)
        self.patch_proj = nn.Linear(patch_size * patch_in_channels, dim)

        # Conditioning
        self.cond_global = ConditionConsolidator(
            cond_dim=cond_dim,
            eq_vocab=eq_vocab,
            bc_vocab=bc_vocab,
            domain_dim=domain_dim,
            eq_embed_dim=eq_embed_dim,
            use_domain_mask=use_domain_mask,
            dropout=dropout,
        )

        self.point_dim = int(point_dim)
        self.point_patchify = None
        if self.point_dim > 0:
            self.point_patchify = PointPatchify(
                patch_size=patch_size,
                point_dim=self.point_dim,
                cond_dim=cond_dim,
                dropout=dropout,
            )

        self.decouple_cond = bool(decouple_cond)

        # Optional fake "LLM" embedding builder
        self.eq_embed_dim = int(eq_embed_dim)
        if self.eq_embed_dim > 0:
            self.eq_embed_eq = nn.Embedding(eq_vocab, self.eq_embed_dim)
            self.eq_embed_bc = nn.Embedding(bc_vocab, self.eq_embed_dim)
            self.eq_embed_domain = nn.Sequential(
                nn.Linear(domain_dim, self.eq_embed_dim),
                nn.SiLU(),
                nn.Linear(self.eq_embed_dim, self.eq_embed_dim),
            )
        else:
            self.eq_embed_eq = None
            self.eq_embed_bc = None
            self.eq_embed_domain = None

        # Transformer blocks
        if self.decouple_cond:
            self.blocks = nn.ModuleList([
                AdaLNGatedDecoupledBlock(
                    dim=dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    cond_dim=cond_dim,
                    dom_frac=dom_frac,
                )
                for _ in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([
                AdaLNGatedBlockCombined(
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

        # INR decoder (optional)
        self.inr_dim = int(inr_dim) if inr_dim is not None else max(1, dim // 2)
        if self.decode_mode == "inr":
            if self.inr_code_mode not in ("mean", "weighted"):
                raise ValueError(f"Unsupported inr_code_mode: {self.inr_code_mode}")
            self.inr_token_norm = nn.LayerNorm(dim)
            self.inr_token_proj = nn.Linear(dim, self.inr_depth * self.inr_dim)
            self.inr_token_gate = nn.Linear(dim, self.inr_depth) if self.inr_code_mode == "weighted" else None
            self.inr_decoder = InrDecoder1D(
                dim=self.inr_dim,
                depth=self.inr_depth,
                coord_dim=self.inr_coord_dim,
            )
            self.inr_out_proj = nn.Linear(self.inr_dim, out_channels)
        else:
            self.inr_token_norm = None
            self.inr_token_proj = None
            self.inr_token_gate = None
            self.inr_decoder = None
            self.inr_out_proj = None

    @staticmethod
    def _pad_1d(x: torch.Tensor, ps: int) -> Tuple[torch.Tensor, int]:
        # x: (B, X, C)
        B, X, C = x.shape
        r = X % ps
        if r == 0:
            return x, 0
        pad = ps - r
        return F.pad(x, (0, 0, 0, pad)), pad

    @staticmethod
    def _patchify_point_mask(point_mask: torch.Tensor, pad_x: int, ps: int) -> torch.Tensor:
        """
        Convert grid-aligned mask (B, X) to token mask (B, Np).
        True indicates valid tokens.
        """
        if point_mask.ndim != 2:
            raise ValueError("point_mask must be 2D")
        if pad_x > 0:
            point_mask = F.pad(point_mask, (0, pad_x), value=False)
        B, Xp = point_mask.shape
        if Xp % ps != 0:
            raise ValueError("point_mask length must be divisible by patch_size after padding")
        pm = point_mask.view(B, Xp // ps, ps)
        return pm.any(dim=-1)

    def _build_eq_embed(self, cond: Dict[str, Any]) -> torch.Tensor:
        eq_id = cond["eq_id"]
        bc_type = cond["bc_type"]
        domain = cond["domain"]
        return (
            self.eq_embed_eq(eq_id)
            + self.eq_embed_bc(bc_type)
            + self.eq_embed_domain(domain)
        )

    def _get_ref_pos(self, length: int, device: torch.device) -> torch.Tensor:
        key = (length, str(device))
        cached = self._ref_cache.get(key)
        if cached is not None and cached.device == device:
            return cached
        x = torch.linspace(0, 1, length, dtype=torch.float32, device=device)
        ref = torch.linspace(0, 1, self.ref_points, dtype=torch.float32, device=device)
        pos = torch.abs(x[:, None] - ref[None, :]).contiguous()  # (X, ref_points)
        self._ref_cache[key] = pos
        return pos

    def forward(self, x: torch.Tensor, cond: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """
        x: (B, X, Cin)
        cond: dict with required keys; will be default-filled if None
        """
        B, X, Cin = x.shape
        ps = self.patch_size

        # Ensure cond exists and has required keys (legacy safety net)
        cond = ensure_cond_defaults(cond, batch_size=B, device=x.device)

        if self.validate_cond:
            # For validation we need to know expected domain_dim; we allow domain_dim to vary
            # if you use multiple datasets with different domain vectors, set validate_cond=False
            validate_cond_dict(cond, batch_size=B, schema=None, allow_missing_optional=True)

        # Pad observation to patch multiple
        x_pad, pad_x = self._pad_1d(x, ps)
        Xp = x_pad.shape[1]
        Np = Xp // ps

        if self.use_ref_pos:
            ref_pos = self._get_ref_pos(Xp, x.device).unsqueeze(0).repeat(B, 1, 1)
            x_pad = torch.cat([x_pad, ref_pos], dim=-1)

        # Patchify observation
        Cin_pad = x_pad.shape[-1]
        tokens = x_pad.reshape(B, Np, ps * Cin_pad)
        h = self.patch_proj(tokens)  # (B, Np, D)

        # Build fake eq_embed if requested and missing
        if self.eq_embed_dim > 0:
            eq_embed = cond.get("eq_embed", None)
            if eq_embed is None or (torch.is_tensor(eq_embed) and eq_embed.numel() == 0):
                cond["eq_embed"] = self._build_eq_embed(cond)

        # Consolidate global condition (B, cond_dim)
        global_cond = self.cond_global(cond)

        # Build point condition tokens (B, Np, cond_dim) if available
        point_cond = None
        key_padding_mask = None

        point = cond.get("point", None)
        if point is not None and (not torch.is_tensor(point) or point.numel() > 0):
            if self.point_patchify is None:
                raise ValueError(
                    "cond includes 'point' but model was created with point_dim=0. "
                    "Set point_dim>0 and ensure point feature channels match."
                )
            point_cond = self.point_patchify(point, num_patches=Np, pad_x=pad_x)

            # Optional point_mask to support padding (token-level)
            pm = cond.get("point_mask", None)
            if pm is not None and (not torch.is_tensor(pm) or pm.numel() > 0):
                # PyTorch MHA expects True for positions to ignore. Our point_mask convention is True=valid.
                if pm.dtype != torch.bool:
                    pm = pm.bool()
                if pm.shape == (B, Np):
                    token_mask = pm
                elif pm.shape == (B, X):
                    token_mask = self._patchify_point_mask(pm, pad_x=pad_x, ps=ps)
                else:
                    raise ValueError(f"point_mask must be (B, Np) or (B, X), got {pm.shape}")
                key_padding_mask = ~token_mask  # True means ignore
        else:
            # No point-wise condition: keep point_cond None -> treated as zeros in block
            point_cond = None
            key_padding_mask = None

        # Transformer blocks
        for blk in self.blocks:
            h = blk(h, global_cond=global_cond, point_cond=point_cond, key_padding_mask=key_padding_mask)

        if self.decode_mode == "inr":
            if self.inr_decoder is None or self.inr_token_proj is None or self.inr_out_proj is None:
                raise RuntimeError("INR decoder is not initialized but decode_mode='inr'")
            coords = cond.get("query_coords", None)
            if coords is None:
                raise ValueError("cond['query_coords'] is required for decode_mode='inr'")
            if coords.ndim != 3:
                raise ValueError("cond['query_coords'] must be (B, N, coord_dim)")
            if coords.shape[0] != B:
                raise ValueError("cond['query_coords'] batch mismatch")
            h_norm = self.inr_token_norm(h)
            token_proj = self.inr_token_proj(h_norm).view(B, Np, self.inr_depth, self.inr_dim)
            if self.inr_token_gate is not None:
                weights = self.inr_token_gate(h_norm)  # (B, Np, depth)
                if pad_x > 0:
                    token_mask = torch.ones((B, Np), device=h.device, dtype=torch.bool)
                    token_mask[:, -1] = False
                    weights = weights.masked_fill(~token_mask[:, :, None], float("-inf"))
                weights = torch.softmax(weights, dim=1)
                code = (weights.unsqueeze(-1) * token_proj).sum(dim=1)
            else:
                code = token_proj.mean(dim=1)
            inr_hidden = self.inr_decoder(coords, code)
            out = self.inr_out_proj(inr_hidden)
            return out

        # Unpatchify output (grid decode)
        out = self.out_proj(h).reshape(B, Xp, self.out_channels)
        if pad_x > 0:
            out = out[:, :X, :]

        return out


class InrDecoder1D(nn.Module):
    def __init__(self, *, dim: int, depth: int, coord_dim: int):
        super().__init__()
        self.depth = int(depth)
        self.layers = nn.ModuleList([])
        for _ in range(self.depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.SiLU(),
                            nn.Linear(dim, 3 * dim, bias=True),
                        ),
                        nn.Sequential(
                            nn.Linear(dim, dim),
                            nn.SiLU(),
                            nn.Linear(dim, dim),
                        ),
                        nn.Linear(coord_dim, dim),
                    ]
                )
            )
        for i in range(self.depth):
            nn.init.zeros_(self.layers[i][0][1].weight)
            nn.init.zeros_(self.layers[i][0][1].bias)

    def forward(self, coords: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        # coords: (B, N, coord_dim), code: (B, depth, dim)
        hidden_state = None
        for idx, (modulation, dense, coord_enc) in enumerate(self.layers):
            hidden_tmp = modulation(code[:, idx, :])
            scale, shift, gate = hidden_tmp.chunk(3, dim=-1)
            tmp = coord_enc(coords)
            if hidden_state is None:
                hidden_state = tmp
            else:
                hidden_state = hidden_state * tmp
            affine = _modulate_inr(hidden_state, shift, scale)
            hidden_state = gate[:, None, :] * dense(affine) + hidden_state
        return hidden_state
