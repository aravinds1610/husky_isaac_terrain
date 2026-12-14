from config import *
import torch.nn.functional as F
import torch
import torch.nn as nn
import numpy as np

# Hilfsfunktionen
def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def get_valid_mask(xyz):
    """
    (B, N, 3) -> (B, N) bool, True = real point. Zero-padding has x = y = z = 0.
    """
    return ~(xyz == 0).all(dim=-1)

def farthest_point_sample(xyz, npoint, valid_mask=None):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
        valid_mask: [B, N] bool or None. When given, padding is only picked
                    once every real point has been chosen, and the search
                    starts from the first real point (deterministic).
    Return:
        centroids: sampled pointcloud index, [B, npoint]
        fresh: [B, npoint] bool, True where the sample is a real point not
               chosen before (False = padding or a repeat)
    """
    device = xyz.device
    B, N, C = xyz.shape

    # Clamp npoint to available points to prevent index out of bounds
    npoint = min(npoint, N)
    if npoint == 0:
        return (torch.zeros(B, 1, dtype=torch.long, device=device),
                torch.zeros(B, 1, dtype=torch.bool, device=device))

    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    fresh = torch.zeros(B, npoint, dtype=torch.bool, device=device)
    distance = torch.ones(B, N).to(device) * 1e10
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    if valid_mask is not None:
        distance[~valid_mask] = -1.0
        farthest = valid_mask.float().argmax(dim=1)
        is_fresh = valid_mask.any(dim=1)
    else:
        farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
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
        is_fresh = max_dist > 0  # 0 = already chosen, -1 = padding
    return centroids, fresh

def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

def query_ball_point(radius, nsample, xyz, new_xyz, valid_mask=None):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
        valid_mask: [B, N] bool or None; padding is kept out of every ball
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    if valid_mask is not None:
        # Padding sits at the origin; push it out of reach (also of the nearest-point fallback)
        sqrdists = sqrdists + (~valid_mask).float().unsqueeze(1) * 1e10
    
    # Find the nearest point in case all points are outside the radius
    nearest_idx = sqrdists.argmin(dim=-1).view(B, S, 1).repeat([1, 1, nsample])
    
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0]
    
    # Safely pad if N < nsample
    if N < nsample:
        pad = torch.full((B, S, nsample - N), N, dtype=torch.long, device=device)
        group_idx = torch.cat([group_idx, pad], dim=-1)
        
    group_idx = group_idx[:, :, :nsample]
    
    # Replace any 'N' (outside radius or padding) with the nearest valid point index
    mask = group_idx == N
    group_idx[mask] = nearest_idx[mask]
    
    return group_idx

# Multi-Scale Grouping (MSG) Layer aus PointNet++ (Abschnitt 3.3)
class PointNetSetAbstractionMsg(nn.Module):
    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list):
        super(PointNetSetAbstractionMsg, self).__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points, valid_mask=None):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
            valid_mask: [B, N] bool or None, True = real point
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
            new_valid_mask: [B, S] bool or None, True = real, non-repeated sample
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        # Clamp S to available points to prevent issues with sparse point clouds
        S = min(self.npoint, N)
        if S == 0:
            # Return dummy output for empty point clouds
            new_xyz = xyz.new_zeros(B, C, 1)
            out_c = sum(convs[-1].out_channels for convs in self.conv_blocks)
            new_points = torch.zeros(B, out_c, 1, device=xyz.device)
            new_valid = None if valid_mask is None else torch.zeros(B, 1, dtype=torch.bool, device=xyz.device)
            return new_xyz, new_points, new_valid
        fps_idx, fresh = farthest_point_sample(xyz, S, valid_mask=valid_mask)
        new_xyz = index_points(xyz, fps_idx)
        new_valid = fresh if valid_mask is not None else None
        new_points_list = []
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz, valid_mask=valid_mask)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, C)
            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz
            grouped_points = grouped_points.permute(0, 3, 2, 1)  # [B, D, K, S]
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points =  F.relu(bn(conv(grouped_points)))
            new_points = torch.max(grouped_points, 2)[0]  # [B, D', S]
            new_points_list.append(new_points)

        new_xyz = new_xyz.permute(0, 2, 1)
        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat, new_valid


class LidarEncoder(nn.Module):
    """
    feat_mean, feat_std: optional per-channel statistics (x, y, z, intensity) used to normalise
        the feature copy of the input (raw intensity is 0-160+, xyz a few metres). Real points
        only; padding stays 0. xyz for sampling and ball query stays in metres, so the radii hold.
    feat_clip: optional bound for the normalised features.
    normalize: normalise even without feat_mean / feat_std; the statistics are then 0 / 1
        placeholders that load_state_dict fills from the checkpoint.
    """
    def __init__(self, num_pts, feat_mean=None, feat_std=None, feat_clip=None, normalize=False):
        super(LidarEncoder, self).__init__()
        self.num_pts = num_pts
        self.feat_clip = feat_clip
        
        # Dynamische Anpassung der Input-Kanäle basierend auf DATATYPE
        if DATA == "TOWTRUCK":
            in_c = 4 # x, y, z, intensity
        elif DATA == "OHW":
            in_c = 4
        elif DATA == "ZOD":
            in_c = 4
        elif DATA == "HUSKY":
            in_c = 4
        else:
            raise ValueError(f"Unsupported DATA type: {DATA}")

        # Optional input normalisation, saved in checkpoints (as in RadarEncoderV3)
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

        # OPTIMIZATION: Increased npoint (128->1024, 64->256) to capture dense geometry
        # Adjusted radii [0.1, 0.2] for finer detail extraction
        # Radii doubled from 0.1/0.2 and 0.2/0.4 m: on husky_og 63% of stage-1 centres had no
        # neighbour within 0.1 m (median range 5.5 m), so the fine scale saw single points
        self.sa1 = PointNetSetAbstractionMsg(1024, [0.2, 0.4], [16, 32], in_c, [[64, 64, 128], [64, 64, 128]])
        self.sa2 = PointNetSetAbstractionMsg(256, [0.4, 0.8], [16, 32], 128+128, [[128, 128, 256], [128, 128, 256]])
        
        # Projektion auf embed dim, damit übereinstimmend mit RGB-HL
        self.proj_hl = nn.Conv1d(515,256,1)
        'LL Fusion:'
        self.proj_ll = nn.Conv1d(259,256,1)

    def forward(self, radar_input, return_masks=False, return_xyz=False):
        """
        Args:
            radar_input (Tensor): Form (B, 4, n_points), 4 Kanäle: x, y, z, intensity.
            return_masks (bool): also return LL / HL padding masks (True = padding
                                 or repeated point), for key_padding_mask in fusion.
        Returns:
            points1: LL features (B, 1024, 256)
            points2: HL features (B, 256, 256)
            with return_masks=True also ll_pad_mask (B, 1024), hl_pad_mask (B, 256)
        """
        B, C, N = radar_input.shape
        # Extrahiere 3D-Koordinaten und benutze alle 4 Kanäle als Features
        xyz = radar_input[:, :3, :] # .transpose(1,2).contiguous()  # (B, n_points, 3)
        points = radar_input # .transpose(1,2).contiguous()           # (B, n_points, 4)
        valid = get_valid_mask(xyz.permute(0, 2, 1))  # zero-padded slots are not real points
        if self.feat_mean is not None:
            points = (radar_input - self.feat_mean) / self.feat_std
            if self.feat_clip is not None:
                points = points.clamp(-self.feat_clip, self.feat_clip)
            points = points * valid.unsqueeze(1)  # padding stays 0
        xyz1, points1, mask1 = self.sa1(xyz, points, valid_mask=valid)
        xyz2, points2, mask2 = self.sa2(xyz1, points1, valid_mask=mask1)

        # konkatenieren mit zugehörigen xyz als positional encoding
        points1 = torch.concat((xyz1, points1), dim=1) # B,259,1024
        points2 = torch.concat((xyz2, points2), dim=1) # B,515,256
        points2 = self.proj_hl(points2).transpose(1,2) # (B,P,C)
        'LL Fusion:'
        points1 = self.proj_ll(points1).transpose(1,2)

        out = [points1, points2]
        if return_masks:
            out += [~mask1, ~mask2]
        if return_xyz:
            # token positions in the sensor frame, (B, P, 3), for the projection prior
            out += [xyz1.transpose(1, 2), xyz2.transpose(1, 2)]
        return tuple(out)
