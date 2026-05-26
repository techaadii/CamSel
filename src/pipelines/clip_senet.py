"""
clip_senet.py
=============
CLIP-SENet model architecture for vehicle re-identification.
Extracted from clipsenet.ipynb — inference only, no training code.

Architecture:
  - ResNetIBN    : ResNet50 with Instance-Batch Normalization (appearance branch)
  - SemanticExtractionModule : CLIP ViT-B/32 visual encoder (semantic branch)
  - AFEMModule   : Adaptive Feature Enhancement Module
  - FusionModule : Fuses appearance + semantic features → 2048-dim embedding
  - CLIP_SENet   : Full model combining all above

Usage:
    from backend.app.core.clip_senet import CLIP_SENet
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        clip_model_name = "openai/clip-vit-base-patch32",
        clip_dim        = 512,
        feat_dim        = 2048,
        num_classes     = 576,   # must match checkpoint
        device          = "cuda",
    )
    model = CLIP_SENet(cfg).to(cfg.device)
    state_dict = torch.load("latest_model.pth", map_location=cfg.device)
    model.load_state_dict(state_dict)
    model.eval()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from transformers import CLIPModel


# ── IBN Layer ─────────────────────────────────────────────────────────────────


class IBN(nn.Module):
    """
    Instance-Batch Normalization.
    Splits feature channels in half:
      - First half  → Instance Normalization  (style-invariant)
      - Second half → Batch Normalization     (discriminative)
    """

    def __init__(self, planes: int) -> None:
        super(IBN, self).__init__()
        half1 = int(planes / 2)
        half2 = planes - half1
        self.IN = nn.InstanceNorm2d(half1, affine=True)
        self.BN = nn.BatchNorm2d(half2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        split_size = x.size(1) // 2
        split = torch.split(x, split_size, 1)
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())
        return torch.cat((out1, out2), 1)


# ── BottleneckIBN ─────────────────────────────────────────────────────────────


class BottleneckIBN(nn.Module):
    """ResNet Bottleneck block with IBN in the first BN layer."""

    expansion = 4

    def __init__(self, inplanes, planes, strides=1, downsample=None):
        super(BottleneckIBN, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = IBN(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, padding=1, stride=strides, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, planes * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.strides = strides

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


# ── ResNetIBN ─────────────────────────────────────────────────────────────────


class ResNetIBN(nn.Module):
    """
    ResNet50 with IBN layers in layer1.
    Appearance feature extractor — outputs 2048-dim vector.
    """

    def __init__(self, config):
        super(ResNetIBN, self).__init__()
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)

        # Replace layer1 with IBN bottlenecks
        layer1_layers = [
            BottleneckIBN(
                64, 64, strides=1, downsample=self.model.layer1[0].downsample
            ),
            BottleneckIBN(256, 64, strides=1),
            BottleneckIBN(256, 64, strides=1),
        ]
        self.model.layer1 = nn.Sequential(*layer1_layers)
        self.model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.model.fc = nn.Identity()
        self.model.out_dim = 2048

    def forward(self, x):
        return self.model(x)


# ── SemanticExtractionModule ──────────────────────────────────────────────────


class SemanticExtractionModule(nn.Module):
    """
    CLIP ViT-B/32 visual encoder.
    Outputs 512-dim CLS token embedding (semantic features).
    CLIP weights are frozen — not updated during training.
    """

    def __init__(self, config):
        super(SemanticExtractionModule, self).__init__()
        self.clip = CLIPModel.from_pretrained(config.clip_model_name)
        self.vision_model = self.clip.vision_model
        self.visual_projection = self.clip.visual_projection
        self.output_dim = config.clip_dim

        # Freeze CLIP weights
        for param in self.vision_model.parameters():
            param.requires_grad = False
        for param in self.visual_projection.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vision_outputs = self.vision_model(pixel_values=x)
        semantic_features = vision_outputs.pooler_output
        semantic_features = self.visual_projection(semantic_features)
        return semantic_features


# ── AFEMModule ────────────────────────────────────────────────────────────────


class AFEMModule(nn.Module):
    """
    Adaptive Feature Enhancement Module.
    Projects 512-dim semantic features → 2048-dim with group-wise
    learnable scaling weights.
    """

    def __init__(self, in_dim, out_dim, groups):
        super(AFEMModule, self).__init__()
        self.groups = groups
        self.in_dim = in_dim
        self.f_linear = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )
        self.W = nn.Parameter(torch.zeros(1, groups) + 1e-3)

    def forward(self, t_s):
        x = self.f_linear(t_s)
        batch, dim = x.shape
        channels_per_group = dim // self.groups
        x_grouped = x.view(batch, self.groups, channels_per_group)
        expanded_weights = self.W.view(1, self.groups, 1)
        weighted_groups = x_grouped * expanded_weights
        weighted_out = weighted_groups.view(batch, dim)
        return x + weighted_out


# ── FusionModule ──────────────────────────────────────────────────────────────


class FusionModule(nn.Module):
    """
    Fuses appearance (2048-dim) and semantic (512-dim) features.
    Concatenates → linear projection → 2048-dim fused embedding.
    """

    def __init__(self, config):
        super(FusionModule, self).__init__()
        self.feat_dim = config.feat_dim
        self.clip_dim = config.clip_dim
        self.dim_reduce = nn.Sequential(
            nn.Linear(self.feat_dim + self.clip_dim, self.feat_dim, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self, visual_features: torch.Tensor, semantic_features: torch.Tensor
    ) -> torch.Tensor:
        f1 = visual_features.view(visual_features.size(0), -1)
        f2 = semantic_features.view(semantic_features.size(0), -1)
        return self.dim_reduce(torch.cat((f1, f2), dim=1))


# ── CLIP_SENet ────────────────────────────────────────────────────────────────


class CLIP_SENet(nn.Module):
    """
    Full CLIP-SENet model for vehicle re-identification.

    Forward pass (training):
        features, logits = model(images, labels)

    Inference (no labels needed — call submodules directly):
        ta       = model.backbone(tensor)
        ts       = model.sem_module(tensor)
        ts_bn    = model.sem_bn(ts)
        ts_prime = model.afem(ts_bn)
        fusion   = model.fusion_module(ta, ts_bn)
        t        = ts_prime + fusion          # ← 2048-dim embedding
    """

    def __init__(self, config) -> None:
        super(CLIP_SENet, self).__init__()

        self.backbone = ResNetIBN(config)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.sem_module = SemanticExtractionModule(config)
        self.sem_bn = nn.BatchNorm1d(config.clip_dim)
        self.afem = AFEMModule(
            in_dim=config.clip_dim,
            out_dim=config.feat_dim,
            groups=32,
        )
        self.fusion_module = FusionModule(config=config)
        self.bottleneck = nn.BatchNorm1d(config.feat_dim)
        self.classifier = nn.Linear(
            in_features=config.feat_dim,
            out_features=config.num_classes,
            bias=False,
        )

    def forward(self, images: torch.Tensor, labels=None):
        ta = self.backbone(images)
        ts = self.sem_module(images)
        ts = self.sem_bn(ts)
        ts_prime = self.afem(ts)
        fusion = self.fusion_module(ta, ts)
        t = ts_prime + fusion

        # ====== NEW: CONFIDENCE PENALTY ======
        # If the model is in .eval() mode (inference time)
        if not self.training:
            # 1. Normalize the embedding vector
            t_norm = F.normalize(t, p=2, dim=1)

            # 2. Normalize the classifier weights
            w_norm = F.normalize(self.classifier.weight, p=2, dim=1)

            # 3. Calculate Cosine Similarity (strictly bounded between -1 and 1)
            cosine_sim = F.linear(t_norm, w_norm)

            scale_factor = 12.0

            logits = cosine_sim * scale_factor
        else:
            # Standard calculation for training
            logits = self.classifier(t)
        # =====================================

        return t, logits
