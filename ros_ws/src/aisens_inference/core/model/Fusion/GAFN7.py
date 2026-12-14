"""
GAFN7 - GAFN2_2 with a camera-trust gate
========================================
GAFN2_2 plus a learned gate that decides, per image patch and channel, how much
of the image to keep, so the block can lean on the points when the camera is
degraded (blur, glare, darkness).

Image path:
  The first version gated only the skip connection, LN(out + w * I). The image
  still entered unscaled through the stage-2 residual (query = I), so the gate
  could never remove it. Here the gate is applied before stage 2 and the image
  enters exactly once:

      w   = CameraTrustGate(I, masked mean of z)        (B, N, C), in (0, 1)
      q   = w * emb + PE                                # PE stays, so patches keep their position
      out = LN(AttnBlock(q, z, z))                      # residual adds q, i.e. w * emb, no extra I

  With w = 0 the output carries no direct image content: only point evidence
  (z) placed by position.

Also inherited from GAFN2_2: LayerNorm on the self-attention residuals, padding
masks on every point-length attention, cached positional embedding, and the
empty-frame fallback.
"""

import torch
import torch.nn as nn
from torch.nn import Linear
from config import PATCH_SIZE

from model.Fusion.GAFN2_2 import GAFN2 as GAFN2_2, safe_key_padding_mask


class CameraTrustGate(nn.Module):
    """
    Per-patch, per-channel trust in the camera: w = sigmoid(MLP([I, z_ctx])).

    z_ctx is the masked mean of the fused point tokens, broadcast to every patch.
    The last bias starts at `init_trust` (sigmoid(2) = 0.88), so training starts
    close to plain GAFN2_2 and learns to lower w where the camera misleads.
    """
    def __init__(self, embed_dim, init_trust=2.0):
        super().__init__()
        self.mlp = nn.Sequential(
            Linear(embed_dim * 2, embed_dim // 2),
            nn.GELU(),
            Linear(embed_dim // 2, embed_dim),
        )
        nn.init.constant_(self.mlp[-1].bias, init_trust)

    def forward(self, img_tokens, z, z_valid=None):
        """
        img_tokens: (B, N, C) image tokens
        z: (B, M, C) fused point tokens
        z_valid: (B, M) bool or None, True = real point
        Returns w: (B, N, C)
        """
        if z_valid is None:
            ctx = z.mean(dim=1, keepdim=True)
        else:
            weights = z_valid.unsqueeze(-1).to(z.dtype)
            ctx = (z * weights).sum(dim=1, keepdim=True) / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        ctx = ctx.expand(-1, img_tokens.size(1), -1)
        return torch.sigmoid(self.mlp(torch.cat([img_tokens, ctx], dim=-1)))


class GAFN7(GAFN2_2):
    """
    GAFN2_2 with a camera-trust gate on the only image path into stage 2.

    Args: as GAFN2_2, plus
        init_trust (float): starting bias of the gate's last layer.

    forward(rgb_feats, pc_feats=None, radar_mask=None)
        radar_mask: optional (B, M) bool, True = padded point slot (any point cloud).
        Returns (out_map, (w1, w2, camera_gate)); camera_gate is (B, N, C).
    """
    def __init__(self,
                 embed_dim=256,
                 patch_size=PATCH_SIZE,
                 num_heads1=8,
                 num_heads2=8,
                 ffn_dim=512,
                 dropout=0.1,
                 grid_size=7,  # Unused, kept for API compatibility
                 init_trust=2.0):
        super().__init__(embed_dim, patch_size, num_heads1, num_heads2, ffn_dim, dropout, grid_size)
        self.camera_gate = CameraTrustGate(embed_dim, init_trust)

    def forward(self, rgb_feats, pc_feats=None, radar_mask=None):
        if pc_feats is None:
            return rgb_feats, None

        valid = None if radar_mask is None else ~radar_mask
        radar_mask, empty = safe_key_padding_mask(radar_mask)

        # 1) Patch & embed image; keep content and position apart for the gate
        q_img = self._patch_and_embed(rgb_feats, self.image_proj)
        pe = self.cached_pe
        emb = q_img - pe

        # 2) Self-attention on point features
        pc_attn, _ = self.radar_self_attn(pc_feats, pc_feats, pc_feats, key_padding_mask=radar_mask)
        pc_refined = self.norm_radar(pc_feats + pc_attn)

        # 3) Stage 1: points -> image
        f_i, w1 = self._attn_block(pc_refined, q_img, q_img, self.attn1)

        # 4) Gating
        gate = torch.sigmoid(self.Wg(f_i) + self.Ug(pc_refined) + self.bg)
        l_i = gate * f_i

        # 5) Self-attention on gated features
        l_attn, _ = self.gated_self_attn(l_i, l_i, l_i, key_padding_mask=radar_mask)
        l_i = self.norm_gated(l_i + l_attn)

        # 6) Blend
        z_i = torch.tanh(self.Wz(l_i) + self.Uz(pc_refined) + self.bz)

        # 7) Camera trust, then stage 2 with the gated image as the only image path
        w_cam = self.camera_gate(q_img, z_i, valid)
        q2 = w_cam * emb + pe
        out2, w2 = self._attn_block(q2, z_i, z_i, self.attn2, key_padding_mask=radar_mask)
        out2 = self.skip_norm(out2)

        # Samples without a single real point fall back to the image alone
        if empty is not None and empty.any():
            out2 = torch.where(empty[:, None, None], self.skip_norm(q_img), out2)

        B, C, H, W = rgb_feats.shape
        out_map = self._reconstruct(out2, H, W)
        return out_map, (w1, w2, w_cam)
