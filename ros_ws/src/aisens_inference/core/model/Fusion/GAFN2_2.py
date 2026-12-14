"""
GAFN2 - Improved GAFN Fusion with Self-Attention
=================================================
Enhanced version of GAFN with:
1. Self-attention on radar features before fusion (Safely Normalized)
2. Self-attention on gated features (Safely Normalized)
3. RGB patches as queries in stage 2
4. Cached Positional Embeddings for massive speed boost (properly registered
   as a buffer so it moves correctly with .to()/.cuda())
5. radar_mask consistently applied across ALL self/cross-attention stages
   that operate over the radar-length sequence (radar self-attn, gated
   self-attn, and stage 2 cross-attn)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Unfold, LayerNorm, MultiheadAttention, Linear, Dropout, Parameter
from config import PATCH_SIZE


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def get_sincos_pos_embed(seq_len: int, dim: int, device: torch.device):
    """
    Generates sinusoidal positional embeddings.
    Returns: (1, seq_len, dim)
    """
    assert dim % 2 == 0, "Embedding dimension must be even"
    pos = torch.arange(seq_len, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device) *
                    -(math.log(10000.0) / dim))
    pe = torch.zeros(seq_len, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


def safe_key_padding_mask(mask):
    """
    Returns (mask_for_attention, empty).

    A sample whose keys are all padding makes softmax return NaN. Those rows are
    unmasked for the attention call; `empty` (B,) marks them so the caller can
    replace their fused output afterwards. Both are None when mask is None.
    """
    if mask is None:
        return None, None
    empty = mask.all(dim=1)
    if empty.any():
        mask = mask.clone()
        mask[empty] = False
    return mask, empty


# -----------------------------------------------------------------------------
# Base Fusion Block with common logic
# -----------------------------------------------------------------------------
class BaseFusionBlock(nn.Module):
    def __init__(self, embed_dim, patch_size, ffn_dim, dropout):
        super().__init__()
        self.embed_dim   = embed_dim
        self.patch_size  = patch_size
        self.ffn_dim     = ffn_dim
        self.dropout_val = dropout

        # Unfold for patches
        self.unfold = Unfold(kernel_size=patch_size, stride=patch_size)

        # Norms & FFN
        self.norm_q   = LayerNorm(embed_dim)
        self.norm_kv   = LayerNorm(embed_dim)
        self.ffn     = nn.Sequential(
            Linear(embed_dim, ffn_dim),
            nn.ReLU(inplace=True),
            Dropout(dropout),
            Linear(ffn_dim, embed_dim)
        )
        self.norm2   = LayerNorm(embed_dim)
        self.dropout = Dropout(dropout)

        # FIXED: Register cached positional embedding as a non-persistent
        # buffer (not a plain attribute). This ensures it is moved
        # automatically by module.to(device)/.cuda() calls, and that a
        # stale-device tensor can never silently linger after a device
        # change. Non-persistent so it's excluded from state_dict / does
        # not affect checkpoint compatibility.
        self.register_buffer("cached_pe", None, persistent=False)

    def make_mha(self, num_heads):
        return MultiheadAttention(embed_dim=self.embed_dim,
                                  num_heads=num_heads,
                                  dropout=self.dropout_val,
                                  batch_first=True)

    def _patch_and_embed(self, x, proj):
        B, C, H, W = x.shape
        patches = self.unfold(x)
        patches = patches.transpose(1, 2)
        embs    = proj(patches)
        seq_len = embs.size(1)

        # Recompute only if missing, sequence length changed, or device changed.
        # Assigning to self.cached_pe (already a registered buffer) correctly
        # updates the buffer in-place via nn.Module's __setattr__, so it stays
        # in sync with subsequent .to(device) calls.
        if (self.cached_pe is None
                or self.cached_pe.size(1) != seq_len
                or self.cached_pe.device != embs.device):
            self.cached_pe = get_sincos_pos_embed(seq_len, self.embed_dim, embs.device)

        return embs + self.cached_pe

    def _attn_block(self, q, k, v, attn_module, key_padding_mask=None, attn_bias=None):
        """attn_bias: optional float tensor (B * num_heads, L, S) added to the attention logits."""
        qn = self.norm_q(q)
        k = self.norm_kv(k)
        v = self.norm_kv(v)

        if attn_bias is not None and key_padding_mask is not None:
            # Fold the padding mask into the float bias (PyTorch wants matching mask types)
            pad = key_padding_mask[:, None, :].float().masked_fill(key_padding_mask[:, None, :], float('-inf'))
            attn_bias = attn_bias + pad.repeat_interleave(attn_module.num_heads, dim=0)
            key_padding_mask = None
        out, weights = attn_module(qn, k, v, key_padding_mask=key_padding_mask, attn_mask=attn_bias)

        x  = q + self.dropout(out)
        xf = self.ffn(self.norm2(x))
        return x + xf, weights

    def _reconstruct(self, out_seq, H, W):
        B, N, C = out_seq.shape
        ps    = self.patch_size
        Hp, Wp = H // ps, W // ps
        spatial = out_seq.transpose(1, 2).view(B, C, Hp, Wp)
        if ps > 1:
            spatial = F.interpolate(spatial, size=(H, W),
                                    mode='bilinear', align_corners=False)
        return spatial


class GAFN2(BaseFusionBlock):
    """
    GAFN2 - Enhanced TI-Gating Fusion with Self-Attention.

    Improvements over GAFN:
    1. Self-attention on radar features before cross-attention (LayerNorm-stabilized residual)
    2. Self-attention on gated features (l_i) (LayerNorm-stabilized residual)
    3. Uses RGB patches as queries in stage 2 (ensures output matches spatial dims)
    4. Always applies skip connection with LayerNorm
    5. Cached sinusoidal positional embeddings (registered buffer)
    6. Optional radar_mask consistently applied to all radar-length attention ops

    Args:
        embed_dim (int): Feature dimension
        patch_size (int): Patch side length
        num_heads1 (int): Heads for Stage 1
        num_heads2 (int): Heads for Stage 2
        ffn_dim (int): Hidden dim in FFN
        dropout (float): Dropout rate
        grid_size (int): Unused, kept for API compatibility
    """
    def __init__(self,
                 embed_dim=256,
                 patch_size=PATCH_SIZE,
                 num_heads1=8,
                 num_heads2=8,
                 ffn_dim=512,
                 dropout=0.1,
                 grid_size=7):  # Unused, kept for API compatibility with GAFN
        super().__init__(embed_dim, patch_size, ffn_dim, dropout)

        # Stage 1: Radar -> RGB cross-attention
        self.attn1 = self.make_mha(num_heads1)

        # Stage 2: RGB queries -> gated features
        self.attn2 = self.make_mha(num_heads2)

        # Image projection
        self.image_proj = Linear(embed_dim * patch_size * patch_size, embed_dim)

        # Gating parameters
        self.Wg = Linear(embed_dim, embed_dim, bias=False)
        self.Ug = Linear(embed_dim, embed_dim, bias=False)
        self.bg = Parameter(torch.ones(embed_dim) * 0.2)
        self.Wz = Linear(embed_dim, embed_dim, bias=False)
        self.Uz = Linear(embed_dim, embed_dim, bias=False)
        self.bz = Parameter(torch.ones(embed_dim) * 0.2)

        # Skip connection norm
        self.skip_norm = LayerNorm(embed_dim)

        # Self-attention layers
        self.radar_self_attn = self.make_mha(num_heads1)
        self.gated_self_attn = self.make_mha(num_heads1)

        # LayerNorms for the self-attention residuals (prevents exploding variance)
        self.norm_radar = LayerNorm(embed_dim)
        self.norm_gated = LayerNorm(embed_dim)

    def forward(self, rgb_feats, pc_feats=None, radar_mask=None):
        """
        radar_mask: Optional boolean tensor [Batch, Seq_len].
        True for padded zeroes, False for real radar points.
        Applied consistently to every attention operation whose key/value
        (or self-attention) sequence has radar-point length: the radar
        self-attention, the gated-feature self-attention, and the stage 2
        cross-attention (whose k/v = z_i, itself radar-length).
        """
        # Only fuse if point cloud features are provided
        if pc_feats is None:
            return rgb_feats, None

        B, C, H, W = rgb_feats.shape
        radar_mask, empty = safe_key_padding_mask(radar_mask)

        # 1) Patch & embed image (uses cached PE for speed)
        q_img = self._patch_and_embed(rgb_feats, self.image_proj)

        # 2) Self-attention on radar features
        pc_feats_attn, _ = self.radar_self_attn(
            pc_feats, pc_feats, pc_feats, key_padding_mask=radar_mask
        )
        pc_feats_refined = self.norm_radar(pc_feats + pc_feats_attn)

        # 3) Stage1: Radar -> RGB cross-attention
        f_i, w1 = self._attn_block(pc_feats_refined, q_img, q_img, self.attn1)

        # 4) Gating
        gate = torch.sigmoid(self.Wg(f_i) + self.Ug(pc_feats_refined) + self.bg)
        l_i = gate * f_i

        # 5) Self-attention on gated features
        # FIXED: radar_mask now passed here too. l_i has the same sequence
        # length/ordering as the radar points (it derives from f_i, which is
        # query=pc_feats_refined), so padded radar slots must be masked out
        # here for consistency with steps 2 and 7.
        l_i_attn, _ = self.gated_self_attn(
            l_i, l_i, l_i, key_padding_mask=radar_mask
        )
        l_i = self.norm_gated(l_i + l_i_attn)

        # 6) Compute z_i
        z_i = torch.tanh(self.Wz(l_i) + self.Uz(pc_feats_refined) + self.bz)

        # 7) Stage2: Image queries attend to gated features
        # radar_mask applies here because z_i's sequence length matches the radar points
        out2, w2 = self._attn_block(q_img, z_i, z_i, self.attn2, key_padding_mask=radar_mask)

        # 8) Skip connection with RGB features
        out2 = self.skip_norm(out2 + q_img)

        # Samples without a single real point fall back to the image alone
        # (LayerNorm is scale-invariant, so LN(I) matches LN(I + I))
        if empty is not None and empty.any():
            out2 = torch.where(empty[:, None, None], self.skip_norm(q_img), out2)

        # 9) Reconstruct spatial map
        out_map = self._reconstruct(out2, H, W)

        return out_map, (w1, w2)