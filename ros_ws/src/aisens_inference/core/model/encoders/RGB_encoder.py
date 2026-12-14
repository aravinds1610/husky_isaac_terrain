from torchvision.models.segmentation import deeplabv3_resnet50
import torch
import torch.nn as nn

class DeepLabEncoder(nn.Module):
    """
    Deeplabv3 ResNet50 backbone.
    Functions exactly like the 101 version but lighter.
    """
    def __init__(self, pretrained=True):
        super().__init__()

        # CHANGE 1: Load deeplabv3_resnet50 instead of 101
        model = deeplabv3_resnet50(weights='DEFAULT' if pretrained else None)
        
        backbone = model.backbone
        
        for name, param in backbone.named_parameters():
            # Check if the parameter belongs to layer3 or layer4
            if "layer4" in name:
                param.requires_grad = True  # Train these
            else:
                param.requires_grad = False # Freeze Stem
        # ------------------------
            
        # CHANGE 2: Structure remains identical to 101 because ResNet50 
        # shares the same "Bottleneck" architecture (2048 final channels).
        
        # self.low -> conv1, bn1, relu, maxpool, layer1 
        # Output: 256 channels
        self.low = nn.Sequential(*list(backbone.children())[:5])
        
        # self.high -> layer2, layer3, layer4 + ASPP
        # Input to ASPP is 2048 channels (same as ResNet101)
        self.high = nn.Sequential(
            *list(backbone.children())[5:], 
            model.classifier[0] # ASPP module
        )

    def train(self, mode=True):
        """
        requires_grad=False does not stop BatchNorm from updating its running statistics in
        train mode, so frozen BatchNorm layers are kept in eval mode (pretrained statistics).
        """
        super().train(mode)
        if mode:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return self

    def forward(self, x):
        low_feats = self.low(x)
        high_feats = self.high(low_feats)
        return low_feats, high_feats