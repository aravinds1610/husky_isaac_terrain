"""
Radar Encoder V3
================
3-stage hierarchical PointNet++ encoder with a transformer for global context.
Based on RADAR_encoder_v2.py, with sparsity handling added.

Pipeline:
1. Stage 1: N -> 512 points (fine features for LL)
2. Stage 2: 512 -> 128 points (medium features)
3. Stage 3: 128 -> 32 points (coarse features)
4. Transformer: global context on the 32 coarse points
5. Feature propagation: 32 -> 128 points (HL with global context)

Sparsity safety:
Radar point clouds are zero-padded to a fixed size (RADAR_PTS) by the dataset
loader, so some "points" in a sample are placeholder zeros. A validity mask is
computed once from the raw input and threaded through every stage:
  - Farthest Point Sampling prefers real points, and marks a sampled point as
    invalid once it is padding or a repeat of an already chosen point.
  - k-NN grouping prefers real neighbours, and invalid neighbours are excluded
    from the max-pool.
  - The transformer and the feature propagation ignore invalid coarse points.
  - forward(..., return_masks=True) also returns the LL / HL padding masks, so
    the fusion block can ignore those tokens (key_padding_mask convention:
    True = padding).

Changes from the first V3 version:
  - Coarse features are projected to `transformer_dim` (default 256) before the
    transformer, instead of running it at d = 1024 (18.2M -> about 4M params).
  - Positional encoding is computed from the coarse points' xyz instead of a
    learned table indexed by FPS order (that order is arbitrary).
  - The sparse-input warning is off by default and fires at most once.
  - Optional input normalisation of the feature channels (feat_mean / feat_std,
    saved in checkpoints). xyz used for sampling and grouping always stays in metres.
  - RadarEncoderV3.legacy() rebuilds the original layout (d = 1024, learned PE)
    so checkpoints trained with the first V3 version still load.
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import DATA, RADAR_PTS


# =============================================================================
# Helper Functions
# =============================================================================

def square_distance(src, dst):
    """Calculate Euclidean distance between each two points."""
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def get_valid_mask(xyz):
    """
    Returns a boolean mask of shape (B, N) marking which points are 'real'
    (not zero-padding). A point is considered padding if x, y, and z are
    all exactly 0.

    Args:
        xyz: (B, N, 3)
    Returns:
        mask: (B, N) bool, True = real/valid point
    """
    return ~(xyz == 0).all(dim=-1)


def farthest_point_sample(xyz, npoint, valid_mask=None):
    """
    Farthest point sampling for point cloud downsampling.

    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
        valid_mask: (B, N) bool or None. True = real point, False = padding.
                    When provided, real points are always preferred over
                    padding points; padding is only selected once every
                    real point has already been chosen.
    Return:
        centroids: sampled pointcloud index, [B, npoint]
        fresh: (B, npoint) bool, True where the sample is a real point that
               was not chosen before. False marks padding and repeats, which
               FPS has to return once the real points run out.
    """
    device = xyz.device
    B, N, C = xyz.shape

    # Safety clamp: never ask for more samples than the array actually has.
    npoint = min(npoint, N)

    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    fresh = torch.zeros(B, npoint, dtype=torch.bool, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    if valid_mask is not None:
        # Push padding points to the back of the selection order: they'll
        # only be picked once all real points are exhausted.
        distance[~valid_mask] = -1.0
        # Seed the search from a real point where possible.
        farthest = valid_mask.float().argmax(dim=1)  # (B,) index of first True per batch
        is_fresh = valid_mask.any(dim=1)
    else:
        farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
        is_fresh = torch.ones(B, dtype=torch.bool, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        fresh[:, i] = is_fresh
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        if valid_mask is not None:
            dist[~valid_mask] = -1.0  # padding never looks "far away"
        mask = dist < distance
        distance[mask] = dist[mask]
        max_dist, farthest = torch.max(distance, -1)
        # A chosen point has distance 0 and padding -1, so the next pick is
        # new only while some unchosen real point is still farther than 0.
        is_fresh = max_dist > 0
    return centroids, fresh


def index_points(points, idx):
    """Index points based on indices."""
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def knn_point(nsample, xyz, new_xyz, valid_mask=None):
    """
    k-NN query for sparse point clouds.

    Args:
        nsample: number of neighbors to find
        xyz: (B, N, 3) source points
        new_xyz: (B, S, 3) query points
        valid_mask: (B, N) bool or None. True = real point. When provided,
                    padding points are penalized so real points are always
                    preferred as neighbors when they exist; padding is only
                    used as a fallback if there truly aren't enough real
                    neighbors nearby.
    Returns:
        group_idx: (B, S, K) neighbour indices
        neighbour_valid: (B, S, K) bool, or None without valid_mask
    """
    sqrdists = square_distance(new_xyz, xyz)  # (B, S, N)
    if valid_mask is not None:
        penalty = (~valid_mask).float().unsqueeze(1) * 1e10  # (B, 1, N)
        sqrdists = sqrdists + penalty
    nsample = min(nsample, xyz.shape[1])
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    if valid_mask is None:
        return group_idx, None
    neighbour_valid = torch.gather(
        valid_mask.unsqueeze(1).expand(-1, group_idx.shape[1], -1), 2, group_idx
    )
    return group_idx, neighbour_valid


# =============================================================================
# PointNet++ Set Abstraction Layer with k-NN
# =============================================================================

class PointNetSetAbstractionKnn(nn.Module):
    """
    PointNet++ Set Abstraction layer using k-NN instead of ball query.
    Better suited for sparse radar point clouds.
    """
    def __init__(self, npoint, nsample_list, in_channel, mlp_list):
        super().__init__()
        self.npoint = npoint
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()

        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3  # +3 for relative xyz
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points, valid_mask=None):
        """
        Args:
            xyz: (B, 3, N) - point coordinates
            points: (B, C, N) - point features
            valid_mask: (B, N) bool or None - True = real (non-padding) point
        Returns:
            new_xyz: (B, 3, S) - downsampled coordinates
            new_points: (B, C', S) - aggregated features
            new_valid_mask: (B, S) bool or None - True = real, non-repeated sample
        """
        xyz = xyz.permute(0, 2, 1)  # (B, N, 3)
        if points is not None:
            points = points.permute(0, 2, 1)  # (B, N, C)

        B, N, C = xyz.shape
        S = min(self.npoint, N)

        # Farthest point sampling (mask-aware: prefers real points)
        fps_idx, fresh = farthest_point_sample(xyz, S, valid_mask=valid_mask)
        new_xyz = index_points(xyz, fps_idx)  # (B, S, 3)
        new_valid_mask = fresh if valid_mask is not None else None

        new_points_list = []
        for i, K in enumerate(self.nsample_list):
            # k-NN grouping (mask-aware: prefers real neighbors)
            group_idx, neighbour_valid = knn_point(K, xyz, new_xyz, valid_mask=valid_mask)
            grouped_xyz = index_points(xyz, group_idx)  # (B, S, K, 3)
            grouped_xyz -= new_xyz.view(B, S, 1, 3)  # relative coordinates

            if points is not None:
                grouped_points = index_points(points, group_idx)  # (B, S, K, C)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            grouped_points = grouped_points.permute(0, 3, 2, 1)  # (B, C+3, K, S)

            # Apply MLPs
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points = F.relu(bn(conv(grouped_points)))

            # Drop padding neighbours from the max-pool. Features are >= 0 after
            # ReLU, so zeroing them leaves the max over real neighbours unchanged.
            if neighbour_valid is not None:
                grouped_points = grouped_points * neighbour_valid.permute(0, 2, 1).unsqueeze(1)

            # Max pooling over neighbors
            new_points = torch.max(grouped_points, 2)[0]  # (B, C', S)
            new_points_list.append(new_points)

        new_xyz = new_xyz.permute(0, 2, 1)  # (B, 3, S)
        new_points_concat = torch.cat(new_points_list, dim=1)  # (B, sum(C'), S)
        return new_xyz, new_points_concat, new_valid_mask


# =============================================================================
# Lightweight Transformer for Global Context
# =============================================================================

class LightweightTransformer(nn.Module):
    """
    Lightweight transformer encoder for global context on coarse radar features.
    Uses only 2 layers to keep computation reasonable.

    pos_embed='xyz' encodes each token's position from its coordinates.
    pos_embed='learned' is the original table indexed by token order, kept only
    so old checkpoints load.
    """
    def __init__(self, embed_dim=512, num_heads=8, num_layers=2, dropout=0.1,
                 pos_embed='xyz', max_tokens=32):
        super().__init__()
        self.pos_mode = pos_embed

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        # No nested-tensor fast path, so train and eval treat masks identically.
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                                 enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

        if pos_embed == 'learned':
            self.pos_embed = nn.Parameter(torch.randn(1, max_tokens, embed_dim) * 0.02)
        elif pos_embed == 'xyz':
            self.pos_mlp = nn.Sequential(
                nn.Linear(3, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, embed_dim)
            )
        else:
            raise ValueError(f"Unknown pos_embed: {pos_embed}")

    def forward(self, x, xyz, valid_mask=None):
        """
        Args:
            x: (B, C, N) - features from encoder
            xyz: (B, 3, N) - coordinates of those features
            valid_mask: (B, N) bool or None - True = real token
        Returns:
            x: (B, C, N) - refined features with global context
        """
        B, C, N = x.shape
        x = x.permute(0, 2, 1)  # (B, N, C)

        # Add positional encoding
        if self.pos_mode == 'learned':
            x = x + self.pos_embed[:, :N, :]
        else:
            x = x + self.pos_mlp(xyz.permute(0, 2, 1))

        padding_mask = None
        if valid_mask is not None:
            padding_mask = ~valid_mask
            # A sample with no real tokens would make softmax return NaN.
            padding_mask[padding_mask.all(dim=1)] = False

        # Transformer encoding
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        x = self.norm(x)

        return x.permute(0, 2, 1)  # (B, C, N)


# =============================================================================
# Feature Propagation (Upsampling with Global Context)
# =============================================================================

class FeaturePropagation(nn.Module):
    """
    Propagates features from coarse to fine resolution using interpolation.
    Injects global context into higher-resolution features.
    """
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, 1),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channel, out_channel, 1),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(inplace=True)
        )

    def forward(self, xyz_fine, xyz_coarse, points_fine, points_coarse, coarse_valid=None):
        """
        Args:
            xyz_fine: (B, 3, N) - fine point coordinates
            xyz_coarse: (B, 3, S) - coarse point coordinates
            points_fine: (B, C1, N) - fine features
            points_coarse: (B, C2, S) - coarse features with global context
            coarse_valid: (B, S) bool or None - True = real coarse point
        Returns:
            new_points: (B, out_channel, N) - upsampled features
        """
        B, C, N = xyz_fine.shape
        _, _, S = xyz_coarse.shape

        xyz_fine_t = xyz_fine.permute(0, 2, 1)  # (B, N, 3)
        xyz_coarse_t = xyz_coarse.permute(0, 2, 1)  # (B, S, 3)
        points_coarse_t = points_coarse.permute(0, 2, 1)  # (B, S, C2)

        # Compute distances for interpolation
        dists = square_distance(xyz_fine_t, xyz_coarse_t)  # (B, N, S)
        if coarse_valid is not None:
            # Interpolate only from real coarse points (unless a sample has none).
            usable = coarse_valid | ~coarse_valid.any(dim=1, keepdim=True)
            dists = dists + (~usable).float().unsqueeze(1) * 1e10
        dists, idx = dists.sort(dim=-1)
        k = min(3, S)
        dists, idx = dists[:, :, :k], idx[:, :, :k]  # Take up to 3 nearest

        # Inverse distance weighting
        dist_recip = 1.0 / (dists + 1e-8)
        norm = torch.sum(dist_recip, dim=2, keepdim=True)
        weight = dist_recip / norm  # (B, N, k)

        # Interpolate coarse features
        interpolated = torch.sum(
            index_points(points_coarse_t, idx) * weight.unsqueeze(-1),
            dim=2
        )  # (B, N, C2)
        interpolated = interpolated.permute(0, 2, 1)  # (B, C2, N)

        # Concatenate with fine features
        if points_fine is not None:
            new_points = torch.cat([points_fine, interpolated], dim=1)
        else:
            new_points = interpolated

        return self.mlp(new_points)


# =============================================================================
# Main Encoder: RadarEncoderV3
# =============================================================================

class RadarEncoderV3(nn.Module):
    """
    3-stage hierarchical PointNet++ encoder with transformer, padding-aware.

    Args:
        num_pts: number of input point slots (RADAR_PTS)
        transformer_dim: width of the coarse transformer. 1024 = original layout.
        pos_embed: 'xyz' (coordinate-based) or 'learned' (original, order-based)
        feat_mean, feat_std: optional per-channel statistics (length in_c) used to
            normalise the feature copy of the input. Real points only; padding
            stays 0. xyz for sampling and grouping is never normalised.
        normalize: normalise even without feat_mean / feat_std; the statistics are
            then 0 / 1 placeholders that load_state_dict fills from the checkpoint.
        feat_clip: optional bound for the normalised features (e.g. 5.0).
        warn_on_sparse: warn once if a sample has fewer than min_valid_points.

    Returns (forward):
        ll_feats: (B, 512, 256) - Low-level features for LL fusion
        hl_feats: (B, 128, 256) - High-level features with global context
        with return_masks=True also:
        ll_pad_mask: (B, 512) bool - True = padding or repeated point
        hl_pad_mask: (B, 128) bool - True = padding or repeated point
    """
    def __init__(self, num_pts=RADAR_PTS, transformer_dim=256, pos_embed='xyz',
                 feat_mean=None, feat_std=None, feat_clip=None, normalize=False,
                 min_valid_points=8, warn_on_sparse=False):
        super().__init__()
        self.num_pts = num_pts
        self.feat_clip = feat_clip
        self.min_valid_points = min_valid_points
        self.warn_on_sparse = warn_on_sparse
        self._warned = False

        # Input channels based on dataset
        if DATA == "TOWTRUCK":
            in_c = 5  # x, y, z, rcs, doppler
        elif DATA == "OHW":
            in_c = 4
        elif DATA == "ZOD":
            in_c = 5
        else:
            in_c = 5  # default

        # Optional input normalisation. The statistics are saved in checkpoints, so testing
        # and inference use the values the model was trained with
        if (feat_mean is None) != (feat_std is None):
            raise ValueError("Pass both feat_mean and feat_std, or neither")
        if feat_mean is not None or normalize:
            mean = torch.tensor(feat_mean if feat_mean is not None else [0.0] * in_c, dtype=torch.float32).view(1, -1, 1)
            std = torch.tensor(feat_std if feat_std is not None else [1.0] * in_c, dtype=torch.float32).view(1, -1, 1).clamp_min(1e-6)
            if mean.shape[1] != in_c:
                raise ValueError(f"feat_mean needs {in_c} values, got {mean.shape[1]}")
            self.register_buffer("feat_mean", mean)
            self.register_buffer("feat_std", std)
        else:
            self.feat_mean = None
            self.feat_std = None

        # Stage 1: N → 512 points
        self.sa1 = PointNetSetAbstractionKnn(
            npoint=512,
            nsample_list=[16, 32],
            in_channel=in_c,
            mlp_list=[[64, 64, 128], [64, 64, 128]]
        )

        # Stage 2: 512 → 128 points
        self.sa2 = PointNetSetAbstractionKnn(
            npoint=128,
            nsample_list=[16, 32],
            in_channel=256,  # 128+128 from stage 1
            mlp_list=[[128, 128, 256], [128, 128, 256]]
        )

        # Stage 3: 128 → 32 points
        self.sa3 = PointNetSetAbstractionKnn(
            npoint=32,
            nsample_list=[8, 16],
            in_channel=512,  # 256+256 from stage 2
            mlp_list=[[256, 256, 512], [256, 256, 512]]
        )

        # Project stage-3 features (512+512) to the transformer width.
        # Identity at 1024 keeps the original parameter layout.
        if transformer_dim == 1024:
            self.coarse_proj = nn.Identity()
        else:
            self.coarse_proj = nn.Sequential(
                nn.Conv1d(1024, transformer_dim, 1),
                nn.BatchNorm1d(transformer_dim),
                nn.ReLU(inplace=True)
            )

        # Transformer for global context
        self.transformer = LightweightTransformer(
            embed_dim=transformer_dim,
            num_heads=8,
            num_layers=2,
            dropout=0.1,
            pos_embed=pos_embed
        )

        # Feature propagation: 32 → 128 points
        self.fp = FeaturePropagation(
            in_channel=512 + transformer_dim,  # stage2 features + upsampled stage3
            out_channel=256
        )

        # Low-level projection (stage 1 features)
        self.proj_ll = nn.Sequential(
            nn.Conv1d(256 + 3, 256, 1),  # features + xyz
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )

    @classmethod
    def legacy(cls, num_pts=RADAR_PTS, **kwargs):
        """Original V3 layout (d = 1024, learned PE), for loading old checkpoints."""
        return cls(num_pts=num_pts, transformer_dim=1024, pos_embed='learned', **kwargs)

    def forward(self, radar_input, return_masks=False, return_xyz=False):
        """
        Args:
            radar_input: (B, C, N) radar point cloud
            return_masks: also return the LL / HL padding masks
        Returns:
            ll_feats: (B, P, 256) - Low-level features (P points, 256 dim)
            hl_feats: (B, P, 256) - High-level features with global context
            ll_pad_mask, hl_pad_mask: (B, P) bool, only with return_masks=True
        """
        xyz = radar_input[:, :3, :]  # (B, 3, N), metres, used for sampling and grouping

        # Compute validity mask once from the raw input (True = real point,
        # False = zero-padding placeholder).
        valid_mask = get_valid_mask(xyz.permute(0, 2, 1))  # (B, N)

        points = radar_input  # (B, C, N), feature copy
        if self.feat_mean is not None:
            points = (radar_input - self.feat_mean) / self.feat_std
            if self.feat_clip is not None:
                points = points.clamp(-self.feat_clip, self.feat_clip)  # rare outliers (velocity ambiguity)
            points = points * valid_mask.unsqueeze(1)  # padding stays 0

        if self.warn_on_sparse and not self._warned:
            min_valid = valid_mask.sum(dim=1).min().item()
            if min_valid < self.min_valid_points:
                warnings.warn(f"RadarEncoderV3: a sample has only {min_valid} real radar "
                              f"points (< {self.min_valid_points}); its tokens are mostly "
                              f"masked. Further warnings are suppressed.")
                self._warned = True

        # Stage 1: N → 512 points
        xyz1, points1, mask1 = self.sa1(xyz, points, valid_mask=valid_mask)

        # Stage 2: 512 → 128 points
        xyz2, points2, mask2 = self.sa2(xyz1, points1, valid_mask=mask1)

        # Stage 3: 128 → 32 points
        xyz3, points3, mask3 = self.sa3(xyz2, points2, valid_mask=mask2)

        # Transformer for global context
        coarse = self.coarse_proj(points3)  # (B, transformer_dim, 32)
        points3_global = self.transformer(coarse, xyz3, valid_mask=mask3)

        # Feature propagation: 32 → 128 points (inject global context)
        hl_feats = self.fp(xyz2, xyz3, points2, points3_global, coarse_valid=mask3)  # (B, 256, 128)

        # Low-level features (concatenate xyz for positional info)
        ll_feats = self.proj_ll(torch.cat([xyz1, points1], dim=1))  # (B, 256, 512)

        # Transpose to match expected format (B, P, C)
        ll_feats = ll_feats.transpose(1, 2)  # (B, 512, 256)
        hl_feats = hl_feats.transpose(1, 2)  # (B, 128, 256)

        out = [ll_feats, hl_feats]
        if return_masks:
            out += [~mask1, ~mask2]
        if return_xyz:
            # token positions in the sensor frame, (B, P, 3), for the projection prior
            out += [xyz1.transpose(1, 2), xyz2.transpose(1, 2)]
        return tuple(out)
