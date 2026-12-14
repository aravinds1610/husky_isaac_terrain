# Generic Imports
import inspect
import torch
import torch.nn.functional as F
from torch.nn import Module, Sequential, Conv2d, BatchNorm2d, ReLU

# Internal Imports
from model.encoders.RGB_encoder import DeepLabEncoder
from model.encoders.Radar_encoder_v3 import RadarEncoderV3 as RadarEncoder  # padding-aware, returns masks
from model.encoders.LIDAR_encoder import LidarEncoder                       # padding-aware, returns masks
from model.Fusion.GAFN6 import GAFN6 as GAFN  # radar+LiDAR pre-fusion, camera-trust gate
from model.decoders.basic_decoder import basicDecoder
from config import *
import calibration

# In eval mode nn.MultiheadAttention switches to a "fast path" that materialises the full
# attention matrix (~576 MiB for the 1536 merged LL tokens at batch 8) and ran out of memory
# during validation. The regular path (as in training) uses the memory-efficient kernel:
# same results, 1.14 GB instead of 2.78 GB peak for an eval batch of 8.
torch.backends.mha.set_fastpath_enabled(False)


class SegmentationModel(Module):
    """
    Segmentation Model: RGB (DeepLabV3-R50) + radar (Radar_encoder_v3) + LiDAR
    encoders, GAFN6 fusion at two levels, DeepLabV3+ decoder.

    With both radar and LiDAR, GAFN6 fuses them in one call per level; with one
    point cloud it runs its single-cloud path. Encoder padding masks are passed
    to fusion. To switch encoder/fusion versions, change the imports above.

    point_stats: {'radar_mean', 'radar_std', 'lidar_mean', 'lidar_std'} from
    point_stats.py (train.py). RADAR_MEAN / LIDAR_MEAN in config.py override them.
    Without either, the encoders hold placeholders that load_state_dict fills
    from the checkpoint (test.py, predict.py).
    """
    def __init__(self, lidar=False, radar=False, point_stats=None):
        super().__init__()

        # Store flags
        self.use_lidar = lidar
        self.use_radar = radar

        # encoders
        self.rgb_encoder = DeepLabEncoder()
        stats = dict(point_stats or {})
        for key, value in [('radar_mean', RADAR_MEAN), ('radar_std', RADAR_STD),
                           ('lidar_mean', LIDAR_MEAN), ('lidar_std', LIDAR_STD)]:
            if value is not None:
                stats[key] = value
        if radar:
            print("[INFO] Initializing Radar Encoder")
            self.radar_encoder = RadarEncoder(num_pts=RADAR_PTS, feat_mean=stats.get('radar_mean'),
                                              feat_std=stats.get('radar_std'), feat_clip=RADAR_FEAT_CLIP,
                                              normalize=True)
        if lidar:
            print("[INFO] Initializing LiDAR Encoder")
            self.lidar_encoder = LidarEncoder(num_pts=LIDAR_PTS, feat_mean=stats.get('lidar_mean'),
                                              feat_std=stats.get('lidar_std'), feat_clip=LIDAR_FEAT_CLIP,
                                              normalize=True)

        # GAFN6 fuses radar and LiDAR in one call per level, giving one map instead of two
        self.joint_fusion = lidar and radar

        # Projection layers (always initialize if LL_FUSION is enabled)
        if LL_FUSION:
            # Base projection for single modality or RGB-only

            # Override with dual-modality projection if both are present
            if lidar and radar and not self.joint_fusion:
                self.project_ll = Sequential(
                    Conv2d(512, 48, kernel_size=1, bias=False),
                    BatchNorm2d(48), ReLU(inplace=True)
                )
            else:
                self.project_ll = Sequential(
                Conv2d(256, 48, kernel_size=1, bias=False),
                BatchNorm2d(48), ReLU(inplace=True)
            )

        # fusion module (only if modalities are enabled)
        # With 224x224 input: HL=28x28 -> 7x7 patches, LL=56x56 -> 14x14 patches
        self.point_aux = POINT_AUX_LOSS_WEIGHT > 0 and (lidar or radar) and LL_FUSION
        if lidar or radar:
            fusion_kw = dict(camera_gate_mode=CAMERA_GATE_MODE, stage2_query=FUSION_STAGE2_QUERY,
                             input_size=(INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH),
                             projection_prior=USE_PROJECTION_PRIOR, projection_sigma=PROJECTION_SIGMA_PATCHES)
            self.fusion_hl = GAFN(grid_size=7, image_skip=FUSION_IMAGE_SKIP_HL, **fusion_kw)   # HL: 28/4 = 7
            self.fusion_ll = (GAFN(grid_size=14, image_skip=FUSION_IMAGE_SKIP_LL, point_aux=self.point_aux,
                                   point_aux_per_sensor=POINT_AUX_PER_SENSOR, **fusion_kw) if LL_FUSION else None)  # LL: 56/4 = 14
            
            # Only need hl projection if both modalities are present
            if lidar and radar and not self.joint_fusion:
                self.project_hl = Sequential(
                    Conv2d(512, 256, kernel_size=1, bias=False),
                    BatchNorm2d(256), ReLU(inplace=True)
                )

        # Projection prior: fixed sensor -> camera transforms (LiDAR clouds are rectified to the nominal
        # mounting by the dataloader) and the intrinsics of the model input
        self.use_projection = USE_PROJECTION_PRIOR and (lidar or radar)
        if self.use_projection:
            self.register_buffer("T_lidar", torch.tensor(calibration.lidar_nominal_to_cam(), dtype=torch.float32))
            self.register_buffer("T_radar", torch.tensor(calibration.radar_to_cam(), dtype=torch.float32))
            self.register_buffer("K_input", torch.tensor(
                calibration.intrinsics_for(INPUT_IMAGE_WIDTH, INPUT_IMAGE_HEIGHT), dtype=torch.float32))

        # Padding masks from the encoders reach fusion whenever the fusion block accepts them
        fusion_takes_masks = 'radar_mask' in inspect.signature(GAFN.forward).parameters
        self.radar_masks_to_fusion = radar and fusion_takes_masks
        self.lidar_masks_to_fusion = lidar and fusion_takes_masks

        # Point-only auxiliary head: mask logits from the LL point-only map (training only)
        if self.point_aux:
            self.point_aux_head = Sequential(
                Conv2d(256, 64, kernel_size=3, padding=1, bias=False),
                BatchNorm2d(64), ReLU(inplace=True),
                Conv2d(64, 1, kernel_size=1))

        # decoder
        self.decoder = basicDecoder()

    def _project(self, xyz, T):
        """Token positions xyz (B, P, 3) in a sensor frame -> input pixels (B, P, 2); NaN behind the camera."""
        cam = xyz @ T[:3, :3].T + T[:3, 3]
        z = cam[..., 2:3]
        uv = cam[..., :2] / z.clamp_min(1e-3) * torch.stack([self.K_input[0, 0], self.K_input[1, 1]]) \
             + torch.stack([self.K_input[0, 2], self.K_input[1, 2]])
        return torch.where(z > 0.1, uv, torch.full_like(uv, float('nan')))

    @staticmethod
    def _shuffle_pix(pix, pad_mask):
        """Fake calibration (PROJECTION_PRIOR_SHUFFLE): the real tokens of each sample get each other's
        pixel positions in one fixed random order; padding tokens keep theirs."""
        B, P, _ = pix.shape
        pad = pad_mask if pad_mask is not None else torch.zeros(B, P, dtype=torch.bool, device=pix.device)
        key = torch.rand(P, generator=torch.Generator().manual_seed(P)).to(pix.device).expand(B, P)
        # Real tokens first: in random order (receivers) and in their own order (senders)
        receivers = key.masked_fill(pad, float('inf')).argsort(dim=1, stable=True)
        senders = pad.to(torch.int8).argsort(dim=1, stable=True)
        idx = lambda i: i.unsqueeze(-1).expand(-1, -1, 2)
        return pix.scatter(1, idx(receivers), pix.gather(1, idx(senders)))

    def forward(self, rgb, lidar=None, radar=None, return_xai_info=False):
        """
        Forward pass with optional XAI information return.
        
        Args:
            rgb: RGB image tensor [B, 3, H, W]
            lidar: LiDAR point cloud tensor [B, N, 5] or None
            radar: Radar point cloud tensor [B, N, 5] or None
            return_xai_info: If True, return tuple (output, xai_info) with
                            attention weights and fused features for XAI analysis
        
        Returns:
            If return_xai_info=False: segmentation output [B, 1, H, W]
            If return_xai_info=True: (output, xai_info) where xai_info contains:
                - attention_hl: (radar_attn, lidar_attn) high-level attention weights
                - attention_ll: (radar_attn, lidar_attn) low-level attention weights
                - fused_features_hl: high-level fused feature map
                - fused_features_ll: low-level fused feature map
                - point_aux_logits: {'points' / 'radar' / 'lidar': ([B, 1, H, W] mask logits from
                  those points alone, [B] bool no real points)} (training with
                  POINT_AUX_LOSS_WEIGHT > 0 only, else None)
        """
        # Encode features
        ll_rgb, hl_rgb = self.rgb_encoder(rgb)
        
        # Initialize variables for XAI info collection
        ll_radar, hl_radar = None, None
        ll_lidar, hl_lidar = None, None
        attn_hl_radar, attn_hl_lidar = None, None
        attn_ll_radar, attn_ll_lidar = None, None
        
        ll_radar_mask, hl_radar_mask = None, None
        ll_lidar_mask, hl_lidar_mask = None, None
        ll_radar_pix, hl_radar_pix = None, None
        ll_lidar_pix, hl_lidar_pix = None, None
        if radar is not None:
            out = self.radar_encoder(radar, return_masks=self.radar_masks_to_fusion,
                                     return_xyz=self.use_projection)
            ll_radar, hl_radar = out[:2]
            if self.radar_masks_to_fusion:
                ll_radar_mask, hl_radar_mask = out[2:4]
            if self.use_projection:
                ll_radar_pix, hl_radar_pix = (self._project(x, self.T_radar) for x in out[-2:])
        if lidar is not None:
            out = self.lidar_encoder(lidar, return_masks=self.lidar_masks_to_fusion,
                                     return_xyz=self.use_projection)
            ll_lidar, hl_lidar = out[:2]
            if self.lidar_masks_to_fusion:
                ll_lidar_mask, hl_lidar_mask = out[2:4]
            if self.use_projection:
                ll_lidar_pix, hl_lidar_pix = (self._project(x, self.T_lidar) for x in out[-2:])
        if self.use_projection and PROJECTION_PRIOR_SHUFFLE:
            if radar is not None:
                ll_radar_pix = self._shuffle_pix(ll_radar_pix, ll_radar_mask)
                hl_radar_pix = self._shuffle_pix(hl_radar_pix, hl_radar_mask)
            if lidar is not None:
                ll_lidar_pix = self._shuffle_pix(ll_lidar_pix, ll_lidar_mask)
                hl_lidar_pix = self._shuffle_pix(hl_lidar_pix, hl_lidar_mask)
        # Single-cloud fusion blocks call their point inputs `radar_*`, whichever sensor it is
        kw = lambda **a: {k: v for k, v in a.items() if v is not None}
        ll_radar_kw = kw(radar_mask=ll_radar_mask, radar_pix=ll_radar_pix)
        hl_radar_kw = kw(radar_mask=hl_radar_mask, radar_pix=hl_radar_pix)
        ll_lidar_kw = kw(radar_mask=ll_lidar_mask, radar_pix=ll_lidar_pix)
        hl_lidar_kw = kw(radar_mask=hl_lidar_mask, radar_pix=hl_lidar_pix)

        # Fuse low-level features
        ll_fused = None
        ll_fused_radar, ll_fused_lidar = None, None

        if LL_FUSION and self.joint_fusion:
            ll_fused, attn_ll_radar = self.fusion_ll(
                ll_rgb, radar_feats=ll_radar, lidar_feats=ll_lidar,
                radar_mask=ll_radar_mask, lidar_mask=ll_lidar_mask,
                radar_pix=ll_radar_pix, lidar_pix=ll_lidar_pix)
            ll_fused = self.project_ll(ll_fused)
        elif LL_FUSION:
            if radar is not None:
                ll_fused_radar, attn_ll_radar = self.fusion_ll(ll_rgb, ll_radar, **ll_radar_kw)
            if lidar is not None:
                ll_fused_lidar, attn_ll_lidar = self.fusion_ll(ll_rgb, ll_lidar, **ll_lidar_kw)

            if radar is not None and lidar is not None:
                ll_fused = torch.cat([ll_fused_radar, ll_fused_lidar], dim=1)
                ll_fused = self.project_ll(ll_fused)
            elif radar is not None:
                ll_fused = self.project_ll(ll_fused_radar)
            elif lidar is not None:
                ll_fused = self.project_ll(ll_fused_lidar)
            else:
                ll_fused = self.project_ll(ll_rgb)

        # Fuse high-level features
        hl_fused_radar, hl_fused_lidar = None, None
        
        if self.joint_fusion:
            # One call: radar and LiDAR meet inside GAFN6 (either may be None at run time)
            hl_fused, attn_hl_radar = self.fusion_hl(
                hl_rgb, radar_feats=hl_radar, lidar_feats=hl_lidar,
                radar_mask=hl_radar_mask, lidar_mask=hl_lidar_mask,
                radar_pix=hl_radar_pix, lidar_pix=hl_lidar_pix)
        else:
            if radar is not None:
                hl_fused_radar, attn_hl_radar = self.fusion_hl(hl_rgb, hl_radar, **hl_radar_kw)
            if lidar is not None:
                hl_fused_lidar, attn_hl_lidar = self.fusion_hl(hl_rgb, hl_lidar, **hl_lidar_kw)

        if self.joint_fusion:
            pass  # hl_fused already holds the single GAFN6 output
        elif radar is not None and lidar is not None:
            hl_fused = torch.cat([hl_fused_radar, hl_fused_lidar], dim=1)
            hl_fused = self.project_hl(hl_fused)
        elif radar is not None:
            hl_fused = hl_fused_radar
        elif lidar is not None:
            hl_fused = hl_fused_lidar
        else:
            hl_fused = hl_rgb

        # Decode
        out = self.decoder(hl_fused, ll_fused)

        # Point-only auxiliary prediction (the LL fusion returns its map in training only)
        point_aux_logits = None
        if self.point_aux:
            # Joint fusion gives 'points' (radar + LiDAR), 'radar' and 'lidar'; separate fusion calls
            # give one 'points' map per sensor, named after that sensor
            maps = {}
            for sensor, attn in (('radar', attn_ll_radar), ('lidar', attn_ll_lidar)):
                if isinstance(attn, dict) and attn.get('point_maps'):
                    for name, entry in attn['point_maps'].items():
                        maps[name if self.joint_fusion else sensor] = entry
            if maps:
                point_aux_logits = {
                    name: (F.interpolate(self.point_aux_head(m), size=rgb.shape[-2:], mode='bilinear',
                                         align_corners=False), no_points)
                    for name, (m, no_points) in maps.items()}

        if return_xai_info:
            xai_info = {
                'attention_hl': (attn_hl_radar, attn_hl_lidar),
                'attention_ll': (attn_ll_radar, attn_ll_lidar),
                'fused_features_hl': hl_fused,
                'fused_features_ll': ll_fused,
                'point_aux_logits': point_aux_logits,
                # Also include pre-fusion features for detailed analysis
                'encoder_features': {
                    'rgb_hl': hl_rgb,
                    'rgb_ll': ll_rgb,
                    'radar_hl': hl_radar,
                    'radar_ll': ll_radar,
                    'radar_ll_pad_mask': ll_radar_mask,
                    'radar_hl_pad_mask': hl_radar_mask,
                    'lidar_ll_pad_mask': ll_lidar_mask,
                    'lidar_hl_pad_mask': hl_lidar_mask,
                    'lidar_hl': hl_lidar,
                    'lidar_ll': ll_lidar,
                }
            }
            return out, xai_info
            
        return out

