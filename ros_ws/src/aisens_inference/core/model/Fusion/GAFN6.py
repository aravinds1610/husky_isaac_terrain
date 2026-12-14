"""
GAFN6 - Radar/LiDAR Pre-Fusion + RGB Cascade
============================================
Extension of GAFN2_2 that lets radar and LiDAR interact before either meets
the image, instead of fusing each with the image separately and only meeting
in a 1x1 conv afterwards.

Old flow (GAFN2, called twice):
    RGB <-> Radar  ->  fused_radar
    RGB <-> Lidar  ->  fused_lidar
    fused = project(concat(fused_radar, fused_lidar))   # only place they interact

New flow (GAFN6, called once):
    Radar <-> LiDAR cross-attention, both directions -> merged point tokens
    merged points <-> RGB cascade                    -> GAFN2_2 two-stage fusion

Design choices:
  - Symmetric pre-fusion: radar queries LiDAR AND LiDAR queries radar. The
    merged sequence is [radar tokens ; LiDAR tokens], so LiDAR geometry with no
    radar point nearby is kept, and an empty radar frame no longer empties the
    whole point stream.
  - A learned modality embedding is added to each half so the cascade can tell
    radar tokens from LiDAR tokens.
  - Optional 3D positional encodings (radar_xyz / lidar_xyz) ground the
    cross-attention spatially. Without them it relies on features, which
    already include xyz from the encoders.
  - Every attention stage has its own residual + LayerNorm (as in GAFN2_2),
    and padding masks are applied to every point-length key set. Samples with
    no real points fall back safely instead of producing NaN.
  - camera_gate=True applies GAFN7's camera-trust gate to the stage-2 image
    query, so a degraded camera can be down-weighted.
  - If only one of radar/LiDAR is available, GAFN6 degrades to a GAFN2_2-style
    single-cloud fusion.
  - stage2_query="learnable" (RIGATING): stage 2 is read by a learnable query
    grid instead of the image patches, and image_skip=False drops the image
    term from the output. The image then reaches the output only through the
    point tokens, so the points cannot be bypassed.
  - point_aux=True adds a point-only branch (training only): a learnable query
    grid reads the merged point tokens, without the image, and the resulting map
    is returned as xai_info['point_maps'] for an auxiliary mask loss.
"""

import math

import torch
import torch.nn as nn
from torch.nn import Linear, LayerNorm, Parameter
from config import PATCH_SIZE

from model.Fusion.GAFN2_2 import BaseFusionBlock, safe_key_padding_mask
from model.Fusion.GAFN7 import CameraTrustGate


# -----------------------------------------------------------------------------
# Optional 3D positional embedding for point clouds
# -----------------------------------------------------------------------------
class PointPosEmbed(nn.Module):
    """
    Small MLP that maps raw (x, y, z) coordinates to the model's embed_dim,
    so radar/lidar cross-attention can be spatially grounded rather than
    relying purely on feature-content similarity.

    xyz: [B, N, 3] -> [B, N, embed_dim]
    """
    def __init__(self, embed_dim, hidden_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            Linear(3, hidden_dim),
            nn.ReLU(inplace=True),
            Linear(hidden_dim, embed_dim)
        )

    def forward(self, xyz):
        return self.mlp(xyz)


# -----------------------------------------------------------------------------
# Radar <-> Lidar pre-fusion stage
# -----------------------------------------------------------------------------
class CrossModalUpdate(nn.Module):
    """
    One direction of the radar/LiDAR exchange: query tokens attend to the other
    cloud, then a gate blends the informed tokens back with the originals so
    unhelpful context can be suppressed.
    """
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_q = LayerNorm(embed_dim)
        self.norm_kv = LayerNorm(embed_dim)
        self.norm_out = LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.Wg = Linear(embed_dim, embed_dim, bias=False)
        self.Ug = Linear(embed_dim, embed_dim, bias=False)
        self.bg = Parameter(torch.ones(embed_dim) * 0.2)

    def forward(self, query, other, other_mask, other_empty):
        kv = self.norm_kv(other)
        out, weights = self.attn(self.norm_q(query), kv, kv, key_padding_mask=other_mask)
        informed = self.norm_out(query + self.dropout(out))
        gate = torch.sigmoid(self.Wg(informed) + self.Ug(query) + self.bg)
        merged = gate * informed + (1 - gate) * query
        # Nothing to learn from an empty cloud: keep the query tokens as they are
        if other_empty is not None and other_empty.any():
            merged = torch.where(other_empty[:, None, None], query, merged)
        return merged, weights


class RadarLidarPreFusion(nn.Module):
    """
    Lets radar and LiDAR "meet" before either one talks to RGB.

    1) Each modality is refined with self-attention (as in GAFN2_2).
    2) Radar queries LiDAR, and LiDAR queries radar, each followed by a gate
       that blends the informed tokens with the refined originals.
    3) The two token sets are tagged with a modality embedding and
       concatenated: output length = radar length + LiDAR length.
    """
    def __init__(self, embed_dim, num_heads, dropout, use_pos_embed=True):
        super().__init__()
        self.use_pos_embed = use_pos_embed
        if use_pos_embed:
            self.radar_pos = PointPosEmbed(embed_dim)
            self.lidar_pos = PointPosEmbed(embed_dim)

        # Self-attention refinement per modality
        self.radar_self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.lidar_self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_radar_self = LayerNorm(embed_dim)
        self.norm_lidar_self = LayerNorm(embed_dim)

        # Cross-attention in both directions
        self.radar_from_lidar = CrossModalUpdate(embed_dim, num_heads, dropout)
        self.lidar_from_radar = CrossModalUpdate(embed_dim, num_heads, dropout)

        # Modality tags for the merged sequence
        self.radar_type = Parameter(torch.zeros(1, 1, embed_dim))
        self.lidar_type = Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.radar_type, std=0.02)
        nn.init.normal_(self.lidar_type, std=0.02)

    def forward(self, radar_feats, lidar_feats, radar_mask=None, lidar_mask=None,
                radar_xyz=None, lidar_xyz=None):
        B = radar_feats.size(0)
        r_mask, r_empty = safe_key_padding_mask(radar_mask)
        l_mask, l_empty = safe_key_padding_mask(lidar_mask)

        # Optional spatial grounding
        if self.use_pos_embed and radar_xyz is not None:
            radar_feats = radar_feats + self.radar_pos(radar_xyz)
        if self.use_pos_embed and lidar_xyz is not None:
            lidar_feats = lidar_feats + self.lidar_pos(lidar_xyz)

        # 1) Self-attention refinement (weights not needed: lets PyTorch use the fused kernel)
        r_attn, _ = self.radar_self_attn(radar_feats, radar_feats, radar_feats,
                                         key_padding_mask=r_mask, need_weights=False)
        radar_refined = self.norm_radar_self(radar_feats + r_attn)

        l_attn, _ = self.lidar_self_attn(lidar_feats, lidar_feats, lidar_feats,
                                         key_padding_mask=l_mask, need_weights=False)
        lidar_refined = self.norm_lidar_self(lidar_feats + l_attn)

        # 2) Both directions
        radar_merged, rl_weights = self.radar_from_lidar(radar_refined, lidar_refined, l_mask, l_empty)
        lidar_merged, lr_weights = self.lidar_from_radar(lidar_refined, radar_refined, r_mask, r_empty)

        # 3) Tag and concatenate
        merged = torch.cat([radar_merged + self.radar_type, lidar_merged + self.lidar_type], dim=1)

        merged_mask = None
        if radar_mask is not None or lidar_mask is not None:
            rm = radar_mask if radar_mask is not None else radar_feats.new_zeros(B, radar_feats.size(1), dtype=torch.bool)
            lm = lidar_mask if lidar_mask is not None else lidar_feats.new_zeros(B, lidar_feats.size(1), dtype=torch.bool)
            merged_mask = torch.cat([rm, lm], dim=1)

        return merged, merged_mask, rl_weights, lr_weights


# -----------------------------------------------------------------------------
# GAFN6: pre-fusion + GAFN2_2-style RGB cascade
# -----------------------------------------------------------------------------
class GAFN6(BaseFusionBlock):
    def __init__(self,
                 embed_dim=256,
                 patch_size=PATCH_SIZE,
                 num_heads1=8,
                 num_heads2=8,
                 ffn_dim=512,
                 dropout=0.1,
                 use_pos_embed=False,  # needs radar_xyz / lidar_xyz, which the encoders don't return yet
                 camera_gate=True,
                 init_trust=2.0,
                 camera_gate_mode="balanced",
                 projection_prior=False,
                 projection_sigma=1.0,
                 input_size=(224, 224),
                 stage2_query="image",
                 image_skip=True,
                 point_aux=False,
                 point_aux_per_sensor=True,
                 grid_size=7):  # patch grid of the fused feature map (learnable queries)
        super().__init__(embed_dim, patch_size, ffn_dim, dropout)
        if camera_gate_mode not in ("balanced", "query"):
            raise ValueError(f"camera_gate_mode must be 'balanced' or 'query', got {camera_gate_mode!r}")
        if stage2_query not in ("image", "learnable"):
            raise ValueError(f"stage2_query must be 'image' or 'learnable', got {stage2_query!r}")
        if stage2_query == "learnable" and camera_gate and camera_gate_mode == "query":
            raise ValueError("camera_gate_mode='query' gates the image query of stage 2; "
                             "use 'balanced' with stage2_query='learnable'")
        self.camera_gate_mode = camera_gate_mode
        self.stage2_query, self.image_skip = stage2_query, image_skip
        self.grid_size = grid_size
        if stage2_query == "learnable":
            # RIGATING: one learnable query per output patch (the position code is added in forward)
            self.query = Parameter(torch.randn(grid_size * grid_size, embed_dim))

        # Point-only auxiliary branch: a query grid reads the point tokens without the image
        self.point_aux = point_aux
        self.point_aux_per_sensor = point_aux_per_sensor
        if point_aux:
            self.aux_query = Parameter(torch.randn(grid_size * grid_size, embed_dim))
            self.aux_attn = nn.MultiheadAttention(embed_dim, num_heads2, dropout=dropout, batch_first=True)
            self.aux_norm_q = LayerNorm(embed_dim)
            self.aux_norm_kv = LayerNorm(embed_dim)
            self.aux_norm_out = LayerNorm(embed_dim)
        self.num_heads1, self.num_heads2 = num_heads1, num_heads2

        # Projection prior: point tokens attend to (and are attended by) the image patches they
        # project onto. Bias = -(distance in patches)^2 / (2 sigma^2), one learnable sigma per stage.
        self.projection_prior = projection_prior
        self.input_size = input_size  # (H, W) of the model input the pixel coordinates refer to
        if projection_prior:
            self.log_sigma = Parameter(torch.full((2,), math.log(projection_sigma)))

        # Radar <-> Lidar pre-fusion (only used when both modalities present)
        self.pre_fusion = RadarLidarPreFusion(embed_dim, num_heads1, dropout, use_pos_embed)

        # Single-modality self-attention refinement (fallback path, mirrors GAFN2_2)
        self.solo_self_attn = nn.MultiheadAttention(
            embed_dim, num_heads1, dropout=dropout, batch_first=True)
        self.norm_solo = LayerNorm(embed_dim)

        # Image projection
        self.image_proj = Linear(embed_dim * patch_size * patch_size, embed_dim)

        # Stage 1 & 2 cross-attention (points <-> RGB), same as GAFN2_2
        self.attn1 = self.make_mha(num_heads1)
        self.attn2 = self.make_mha(num_heads2)

        # Gating parameters for the RGB cascade (same as GAFN2_2)
        self.Wg = Linear(embed_dim, embed_dim, bias=False)
        self.Ug = Linear(embed_dim, embed_dim, bias=False)
        self.bg = Parameter(torch.ones(embed_dim) * 0.2)
        self.Wz = Linear(embed_dim, embed_dim, bias=False)
        self.Uz = Linear(embed_dim, embed_dim, bias=False)
        self.bz = Parameter(torch.ones(embed_dim) * 0.2)

        self.skip_norm = LayerNorm(embed_dim)

        self.gated_self_attn = self.make_mha(num_heads1)
        self.norm_gated = LayerNorm(embed_dim)

        # Camera-trust gate (see GAFN7 and forward)
        self.camera_gate = CameraTrustGate(embed_dim, init_trust) if camera_gate else None
        if self.camera_gate is not None and camera_gate_mode == "balanced":
            # Normalise the two output terms separately, so the gate sets their ratio
            self.norm_img = LayerNorm(embed_dim)
            self.norm_pts = LayerNorm(embed_dim)

    # Distance assumed for points with no usable projection (behind the camera / no calibration):
    # far enough to get little weight, but finite, so such points are not ranked above nearby ones
    _UNPROJECTED_PATCHES = 2.0

    def _projection_bias(self, pix, H, W, stage):
        """
        pix: [B, M, 2] (u, v) input-pixel coordinates of the point tokens, NaN where unusable.
        Returns the stage-1 bias [B * heads, M, N] (points query patches); the stage-2 bias is its
        transpose. N = patch grid of a [., ., H, W] feature map, in _patch_and_embed's row-major order.
        """
        gh, gw = H // self.patch_size, W // self.patch_size
        cell_v, cell_u = self.input_size[0] / gh, self.input_size[1] / gw
        rows = (torch.arange(gh, device=pix.device, dtype=pix.dtype) + 0.5) * cell_v
        cols = (torch.arange(gw, device=pix.device, dtype=pix.dtype) + 0.5) * cell_u
        cv, cu = torch.meshgrid(rows, cols, indexing='ij')
        du = (pix[..., 0:1] - cu.reshape(1, 1, -1)) / cell_u      # [B, M, N] in patches
        dv = (pix[..., 1:2] - cv.reshape(1, 1, -1)) / cell_v
        d2 = torch.nan_to_num(du ** 2 + dv ** 2, nan=self._UNPROJECTED_PATCHES ** 2)
        sigma = self.log_sigma[stage].exp()
        heads = self.num_heads1 if stage == 0 else self.num_heads2
        return (-d2 / (2 * sigma ** 2)).repeat_interleave(heads, dim=0)

    def forward(self, rgb_feats, radar_feats=None, lidar_feats=None,
                radar_mask=None, lidar_mask=None,
                radar_xyz=None, lidar_xyz=None,
                radar_pix=None, lidar_pix=None):
        """
        radar_feats / lidar_feats: [B, N, embed_dim] or None.
        *_mask: True for padded entries, False for real points.
        *_xyz: optional [B, N, 3] raw coordinates for spatial grounding.
        *_pix: optional [B, N, 2] input-pixel coordinates of each token (NaN = not projectable),
               used by the projection prior.

        At least one of radar_feats / lidar_feats must be provided.
        Returns: (fused_map, xai_info)
          xai_info = {
              'rl_weights': radar -> LiDAR attention (None if single modality),
              'lr_weights': LiDAR -> radar attention (None if single modality),
              'w1': stage-1 (points -> RGB) attention weights,
              'w2': stage-2 (RGB -> points) attention weights,
              'camera_gate': per-patch camera trust (None if camera_gate=False),
              'point_maps': {'points' / 'radar' / 'lidar': ([B, C, H, W] point-only map, [B] bool
                             no real points)} (point_aux, training only; else None),
          }
        """
        if radar_feats is None and lidar_feats is None:
            return rgb_feats, None

        B, C, H, W = rgb_feats.shape
        q_img = self._patch_and_embed(rgb_feats, self.image_proj)

        rl_weights, lr_weights = None, None

        if radar_feats is not None and lidar_feats is not None:
            # Both modalities: let them meet before RGB
            merged_points, point_mask, rl_weights, lr_weights = self.pre_fusion(
                radar_feats, lidar_feats,
                radar_mask=radar_mask, lidar_mask=lidar_mask,
                radar_xyz=radar_xyz, lidar_xyz=lidar_xyz)
        else:
            # Single modality fallback: same self-attention refinement as
            # GAFN2_2's radar_self_attn, just modality-agnostic.
            solo = radar_feats if radar_feats is not None else lidar_feats
            point_mask = radar_mask if radar_feats is not None else lidar_mask
            solo_mask, _ = safe_key_padding_mask(point_mask)
            solo_attn, _ = self.solo_self_attn(solo, solo, solo, key_padding_mask=solo_mask,
                                               need_weights=False)
            merged_points = self.norm_solo(solo + solo_attn)

        valid = None if point_mask is None else ~point_mask
        point_mask, empty = safe_key_padding_mask(point_mask)
        pe = self.cached_pe
        n_patches = q_img.shape[1]
        if (self.stage2_query == "learnable" or self.point_aux) and self.grid_size ** 2 != n_patches:
            raise ValueError(f"grid_size {self.grid_size} does not match the {n_patches} patches of a "
                             f"{H}x{W} feature map")

        # Point-only branch (no image): what the points alone say about each patch. With both
        # sensors it also reads radar and LiDAR separately (encoder tokens, before they meet), so
        # each sensor learns to stand alone. Samples whose tokens are all padding get empty = True.
        point_maps = None
        if self.point_aux and self.training:
            def aux_map(tokens, mask):
                mask, no_points = safe_key_padding_mask(mask)
                aq = self.aux_query.unsqueeze(0).expand(B, -1, -1) + pe
                kv = self.aux_norm_kv(tokens)
                a, _ = self.aux_attn(self.aux_norm_q(aq), kv, kv, key_padding_mask=mask, need_weights=False)
                if no_points is None:
                    no_points = torch.zeros(B, dtype=torch.bool, device=tokens.device)
                return self._reconstruct(self.aux_norm_out(aq + a), H, W), no_points
            point_maps = {'points': aux_map(merged_points, None if valid is None else ~valid)}
            if self.point_aux_per_sensor and radar_feats is not None and lidar_feats is not None:
                point_maps['radar'] = aux_map(radar_feats, radar_mask)
                point_maps['lidar'] = aux_map(lidar_feats, lidar_mask)

        # Projection prior (token order matches merged_points: radar first, then LiDAR)
        bias1 = bias2 = None
        if self.projection_prior:
            pix = [p if p is not None else
                   torch.full((B, f.shape[1], 2), float('nan'), device=f.device, dtype=f.dtype)
                   for p, f in [(radar_pix, radar_feats), (lidar_pix, lidar_feats)] if f is not None]
            pix = torch.cat(pix, dim=1)
            bias1 = self._projection_bias(pix, H, W, stage=0)
            bias2 = self._projection_bias(pix, H, W, stage=1).transpose(1, 2)

        # ---- From here on, the GAFN2_2 cascade ----

        emb = q_img - pe  # image content without the position code
        balanced = self.camera_gate is not None and self.camera_gate_mode == "balanced"
        w_cam = None
        if balanced:
            # Camera trust per patch, decided before either stage reads the image, from the image
            # and the point summary. Low trust removes image content from both image paths
            # (stage-1 keys/values and the stage-2 query); the position code stays.
            # The gate sees the normalised image content: in q_img the position code is 2-3x
            # larger than the content and would hide how degraded the image is
            w_cam = self.camera_gate(self.norm_img(emb), merged_points, valid)
            img_tokens = w_cam * emb + pe
        else:
            img_tokens = q_img

        # Stage 1: merged points -> RGB cross-attention
        f_i, w1 = self._attn_block(merged_points, img_tokens, img_tokens, self.attn1, attn_bias=bias1)

        # Gating
        gate = torch.sigmoid(self.Wg(f_i) + self.Ug(merged_points) + self.bg)
        l_i = gate * f_i

        # Self-attention on gated features
        l_i_attn, _ = self.gated_self_attn(l_i, l_i, l_i, key_padding_mask=point_mask,
                                           need_weights=False)
        l_i = self.norm_gated(l_i + l_i_attn)

        # tanh blend
        z_i = torch.tanh(self.Wz(l_i) + self.Uz(merged_points) + self.bz)

        # Stage 2: RGB (or learnable) queries attend to gated/merged points
        if self.stage2_query == "learnable":
            query2 = self.query.unsqueeze(0).expand(B, -1, -1) + pe
            out2, w2 = self._attn_block(query2, z_i, z_i, self.attn2, key_padding_mask=point_mask, attn_bias=bias2)
            if not self.image_skip:
                # The image reaches the output only through the point tokens (stage 1)
                out2 = self.skip_norm(out2)
            elif balanced:
                out2 = self.skip_norm(self.norm_pts(out2) + w_cam * self.norm_img(emb))
            else:
                out2 = self.skip_norm(out2 + q_img)
        elif balanced:
            # Output = LN(points + trust * image), both terms normalised first: LayerNorm
            # after the sum cannot undo the gate, and trust = 0 leaves the point evidence only
            out2, w2 = self._attn_block(img_tokens, z_i, z_i, self.attn2, key_padding_mask=point_mask, attn_bias=bias2)
            out2 = (self.skip_norm(self.norm_pts(out2) + w_cam * self.norm_img(emb)) if self.image_skip
                    else self.skip_norm(out2))
        elif self.camera_gate is not None:
            # "query" mode: the gated image is the only image path (see GAFN7)
            w_cam = self.camera_gate(q_img, z_i, valid)
            q2 = w_cam * (q_img - pe) + pe
            out2, w2 = self._attn_block(q2, z_i, z_i, self.attn2, key_padding_mask=point_mask, attn_bias=bias2)
            out2 = self.skip_norm(out2)
        else:
            out2, w2 = self._attn_block(q_img, z_i, z_i, self.attn2, key_padding_mask=point_mask, attn_bias=bias2)
            out2 = self.skip_norm(out2 + q_img) if self.image_skip else self.skip_norm(out2)

        # Samples without a single real point fall back to the image alone
        if empty is not None and empty.any():
            out2 = torch.where(empty[:, None, None], self.skip_norm(q_img), out2)

        # Reconstruct spatial map
        out_map = self._reconstruct(out2, H, W)

        xai_info = {'rl_weights': rl_weights, 'lr_weights': lr_weights,
                    'w1': w1, 'w2': w2, 'camera_gate': w_cam, 'point_maps': point_maps}
        return out_map, xai_info
