import torch
import torch.nn as nn
import torch.nn.functional as F
from config import *

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block to recalibrate channel-wise feature responses.
    """
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class basicDecoder(nn.Module):
    """
    Improved DeepLabV3+ style decoder with Squeeze-and-Excitation (SE) Attention.
    Replaces the simple convolution block with a dual-conv refinement block.
    """
    def __init__(self):
        super().__init__()
        
        # ---------------------------------------------------------------------
        # Configuration matches AISENS_model.py expectations
        # HL Feats: 256 channels
        # LL Feats: 48 channels (if present)
        # ---------------------------------------------------------------------

        # 1. Path WITH Low-Level Features (256 + 48 = 304 channels)
        self.se_ll = SEBlock(256 + 48)
        self.classifier_ll = nn.Sequential(
            # First Refinement Conv
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Second Refinement Conv (Added for better boundary definition)
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Dropout for regularization
            nn.Dropout(0.1),
            
            # Final Prediction
            nn.Conv2d(256, NUM_CLASSES, 1)
        )
        
        # 2. Path WITHOUT Low-Level Features (Fallback, 256 channels)
        self.se_hl = SEBlock(256)
        self.classifier_hl = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Dropout(0.1),
            
            nn.Conv2d(256, NUM_CLASSES, 1)
        )

    def forward(self, hl_fused, ll_fused_projected=None):
        """
        Args:
            hl_fused: High-level fused features [B, 256, H_hl, W_hl]
            ll_fused_projected: Low-level projected features [B, 48, H_ll, W_ll]
        """
        # 1. Upsample High-Level features to Low-Level resolution (usually 1/4 or 1/8)
        # using the resolution defined in config
        hl_up = F.interpolate(hl_fused, size=(FEAT_LL_H, FEAT_LL_W), 
                              mode='bilinear', align_corners=False)
        
        # 2. Fuse and Refine
        if ll_fused_projected is not None:
            # Resize LL to match HL dimensions if needed
            if ll_fused_projected.shape[2:] != hl_up.shape[2:]:
                ll_fused_projected = F.interpolate(ll_fused_projected, 
                                                   size=hl_up.shape[2:],
                                                   mode='bilinear', 
                                                   align_corners=False)
            # Concatenate
            x = torch.cat([hl_up, ll_fused_projected], dim=1) # [B, 304, H, W]
            
            # Apply SE Attention to weight Semantic (HL) vs Spatial (LL) channels
            x = self.se_ll(x)
            
            # Dual-Conv Refinement
            out = self.classifier_ll(x)
        else:
            # Fallback path
            x = self.se_hl(hl_up)
            out = self.classifier_hl(x)
        
        # 3. Final Upsample to Input Resolution
        out = F.interpolate(out, size=(INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH), 
                           mode='bilinear', align_corners=False)
        
        return out