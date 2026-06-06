# -*- coding: utf-8 -*-
"""
=============================================================================
ARC Multispectral UAV-UGV Plant Disease Detection System
3D CNN Model Architecture with Spectral Attention
=============================================================================

Implements:
1. SpectralAttention3D: Channel-wise attention for band weighting
2. SpectralSpatialBlock: 3D Conv + BatchNorm + ReLU with residual connections
3. SpectralSpatial3DCNN: Complete 3D CNN for disease classification
4. MultiScale3DCNN: Multi-scale feature extraction variant
5. Focal Loss for class imbalance handling
6. Label smoothing cross entropy

Patent Claims Addressed:
- Adaptive spectral band attention weighting (Claim 3)
- Spectral-spatial early stress detection (Claim 2)
- Multi-resolution fusion (Claim 5)

Based on DeepHyperX framework patterns (HamidaEtAl, LiEtAl, HeEtAl).

Author: ARC Research Team
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn import init
import numpy as np
from typing import Optional, Tuple


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance in disease detection.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Reduces the loss contribution from easy examples and focuses
    training on hard misclassified samples.
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, 
                 weight: Optional[torch.Tensor] = None,
                 label_smoothing: float = 0.0,
                 reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = inputs.size(1)
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.zeros_like(inputs)
                smooth_targets.fill_(self.label_smoothing / (n_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 
                                        1.0 - self.label_smoothing)
        
        # Compute softmax probabilities
        p = F.softmax(inputs, dim=1)
        
        # Compute focal weight
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight,
                                   reduction='none')
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - p_t) ** self.gamma
        
        loss = self.alpha * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy with label smoothing for better generalization."""
    
    def __init__(self, smoothing: float = 0.1, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = inputs.size(1)
        log_preds = F.log_softmax(inputs, dim=1)
        
        # Smooth labels
        with torch.no_grad():
            smooth_targets = torch.zeros_like(log_preds)
            smooth_targets.fill_(self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        loss = -(smooth_targets * log_preds).sum(dim=1)
        
        if self.weight is not None:
            weight = self.weight.to(inputs.device)
            loss = loss * weight[targets]
        
        return loss.mean()


# =============================================================================
# ATTENTION MECHANISMS
# =============================================================================

class SpectralAttention3D(nn.Module):
    """
    Spectral Attention Module for adaptive band weighting.
    
    Patent Claim 3: Adaptive spectral band attention weighting
    
    Uses squeeze-and-excitation (SE) mechanism adapted for 3D spectral data:
    1. Global average pooling across spatial dimensions
    2. FC layers to learn channel importance
    3. Sigmoid gating to weight spectral bands
    
    This allows the network to automatically learn which spectral bands
    (and vegetation indices) are most informative for disease detection,
    effectively performing dynamic band selection.
    """
    
    def __init__(self, n_channels: int, reduction: int = 4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        
        reduced = max(n_channels // reduction, 1)
        
        self.fc = nn.Sequential(
            nn.Linear(n_channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, n_channels, bias=False),
            nn.Sigmoid()
        )
        
        # Learnable combination of avg and max pooling
        self.gate_weight = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_out, Bands, H, W) 3D feature map
        
        Returns:
            Attention-weighted feature map of same shape
        """
        b, c, d, h, w = x.size()
        
        # Squeeze: global pooling
        avg_out = self.avg_pool(x).view(b, c)
        max_out = self.max_pool(x).view(b, c)
        
        # Combined descriptor
        combined = self.gate_weight * avg_out + (1 - self.gate_weight) * max_out
        
        # Excitation: learn channel weights
        attention = self.fc(combined).view(b, c, 1, 1, 1)
        
        return x * attention


class SpatialAttention3D(nn.Module):
    """
    Spatial attention module for focusing on disease-affected regions.
    Complements spectral attention for complete spectral-spatial awareness.
    """
    
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(2, 1, kernel_size=(1, kernel_size, kernel_size),
                              padding=(0, padding, padding), bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(combined))
        return x * attention


# =============================================================================
# 3D CNN BUILDING BLOCKS
# =============================================================================

class SpectralSpatialBlock(nn.Module):
    """
    A 3D convolutional block with spectral-spatial learning.
    
    Architecture:
        3D Conv -> BatchNorm -> ReLU -> 3D Conv -> BatchNorm -> ReLU
        + Optional residual connection
        + Optional spectral attention
    """
    
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: Tuple[int, int, int] = (3, 3, 3),
                 use_residual: bool = True,
                 use_attention: bool = True,
                 attention_reduction: int = 4):
        super().__init__()
        
        padding = tuple(k // 2 for k in kernel_size)
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size,
                               padding=padding, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size,
                               padding=padding, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        
        self.use_residual = use_residual
        if use_residual and in_channels != out_channels:
            self.residual_conv = nn.Conv3d(in_channels, out_channels, 
                                           kernel_size=1, bias=False)
            self.residual_bn = nn.BatchNorm3d(out_channels)
        else:
            self.residual_conv = None
        
        self.use_attention = use_attention
        if use_attention:
            self.spectral_attention = SpectralAttention3D(out_channels, 
                                                          reduction=attention_reduction)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.use_attention:
            out = self.spectral_attention(out)
        
        if self.use_residual:
            if self.residual_conv is not None:
                residual = self.residual_bn(self.residual_conv(residual))
            out = out + residual
        
        out = self.relu(out)
        return out


# =============================================================================
# MAIN 3D CNN MODEL
# =============================================================================

class SpectralSpatial3DCNN(nn.Module):
    """
    Production-grade 3D CNN for spectral-spatial plant disease detection.
    
    Architecture Overview:
    
    Input: (B, 1, Bands, H, W) multispectral cube patch
    
    Block 1: 3D Conv (3x3x3) + BN + ReLU -> 3D Conv (3x3x3) + BN + ReLU + MaxPool
    Block 2: 3D Conv (3x3x3) + BN + ReLU -> 3D Conv (3x3x3) + BN + ReLU + MaxPool
    Block 3: 3D Conv (3x3x3) + BN + ReLU -> 3D Conv (3x3x3) + BN + ReLU + MaxPool
    
    + Spectral Attention at each block
    + Residual connections
    
    Global Average Pool -> Flatten
    Dense(512) -> ReLU -> Dropout
    Dense(256) -> ReLU -> Dropout
    Dense(n_classes) -> Softmax
    
    Outputs: Disease class probabilities + severity
    
    Patent Claims:
    - Spectral-spatial early stress detection using red-edge shift (Claim 2)
    - Adaptive spectral band attention weighting (Claim 3)
    - Severity prediction from spectral degradation patterns (Claim 4)
    """
    
    @staticmethod
    def weight_init(m):
        """Kaiming initialization for convolutional and linear layers."""
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm3d):
            init.ones_(m.weight)
            init.zeros_(m.bias)
    
    def __init__(self, n_bands: int, n_classes: int, patch_size: int = 64,
                 block1_channels: int = 32, block2_channels: int = 64,
                 block3_channels: int = 128,
                 use_spectral_attention: bool = True,
                 attention_reduction: int = 4,
                 use_residual: bool = True,
                 fc1_size: int = 512, fc2_size: int = 256,
                 dropout_rate: float = 0.5):
        super().__init__()
        
        self.n_bands = n_bands
        self.n_classes = n_classes
        self.patch_size = patch_size
        
        # Block 1: Initial spectral-spatial feature extraction
        self.block1 = SpectralSpatialBlock(
            1, block1_channels, kernel_size=(3, 3, 3),
            use_residual=use_residual,
            use_attention=use_spectral_attention,
            attention_reduction=attention_reduction
        )
        self.pool1 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        
        # Block 2: Deeper spectral-spatial features
        self.block2 = SpectralSpatialBlock(
            block1_channels, block2_channels, kernel_size=(3, 3, 3),
            use_residual=use_residual,
            use_attention=use_spectral_attention,
            attention_reduction=attention_reduction
        )
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        
        # Block 3: Deep spectral-spatial extraction
        self.block3 = SpectralSpatialBlock(
            block2_channels, block3_channels, kernel_size=(3, 3, 3),
            use_residual=use_residual,
            use_attention=use_spectral_attention,
            attention_reduction=attention_reduction
        )
        self.pool3 = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # Spatial attention after blocks
        self.spatial_attention = SpatialAttention3D(kernel_size=3)
        
        # Classification head
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(block3_channels, fc1_size)
        self.bn_fc1 = nn.BatchNorm1d(fc1_size)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        
        self.fc2 = nn.Linear(fc1_size, fc2_size)
        self.bn_fc2 = nn.BatchNorm1d(fc2_size)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        
        # Disease classification output
        self.classifier = nn.Linear(fc2_size, n_classes)
        
        # Severity regression head (auxiliary output)
        self.severity_head = nn.Sequential(
            nn.Linear(fc2_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Severity score in [0, 1]
        )
        
        # Initialize weights
        self.apply(self.weight_init)
        
        print(f"[SpectralSpatial3DCNN] Input: (1, {n_bands}, {patch_size}, {patch_size})")
        print(f"  Block1: 1 -> {block1_channels} channels")
        print(f"  Block2: {block1_channels} -> {block2_channels} channels")
        print(f"  Block3: {block2_channels} -> {block3_channels} channels")
        print(f"  FC: {block3_channels} -> {fc1_size} -> {fc2_size} -> {n_classes}")
        print(f"  Spectral Attention: {use_spectral_attention}")
        print(f"  Residual Connections: {use_residual}")
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}")
    
    def forward(self, x: torch.Tensor, return_severity: bool = False):
        """
        Forward pass through the 3D CNN.
        
        Args:
            x: (B, 1, Bands, H, W) multispectral cube patches
            return_severity: if True, also return severity scores
        
        Returns:
            class_logits: (B, n_classes) disease class logits
            severity: (B, 1) severity scores (optional)
        """
        # Block 1: Initial features
        x = self.block1(x)
        x = self.pool1(x)
        
        # Block 2: Deeper features
        x = self.block2(x)
        x = self.pool2(x)
        
        # Block 3: Deep features with spatial attention
        x = self.block3(x)
        x = self.spatial_attention(x)
        
        # Global pooling
        x = self.pool3(x)
        
        # Flatten
        x = self.flatten(x)
        
        # Dense layers
        x = self.dropout1(F.relu(self.bn_fc1(self.fc1(x))))
        x = self.dropout2(F.relu(self.bn_fc2(self.fc2(x))))
        
        # Classification
        class_logits = self.classifier(x)
        
        if return_severity:
            severity = self.severity_head(x)
            return class_logits, severity
        
        return class_logits


# =============================================================================
# MULTI-SCALE VARIANT  
# =============================================================================

class MultiScale3DCNN(nn.Module):
    """
    Multi-scale 3D CNN that processes patches at different resolutions.
    
    Patent Claim 5: Multi-resolution fusion (canopy + leaf level)
    
    Processes input at multiple spatial scales and fuses features
    for robust disease detection across different viewing distances.
    """
    
    @staticmethod
    def weight_init(m):
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm3d):
            init.ones_(m.weight)
            init.zeros_(m.bias)
    
    def __init__(self, n_bands: int, n_classes: int, 
                 scales: list = [32, 64], dropout_rate: float = 0.5):
        super().__init__()
        
        self.scales = scales
        self.n_bands = n_bands
        self.n_classes = n_classes
        
        # Create a separate branch for each scale
        self.branches = nn.ModuleList()
        branch_out_dim = 128
        
        for scale in scales:
            branch = nn.Sequential(
                # Block 1
                nn.Conv3d(1, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
                # Block 2
                nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
                # Block 3
                nn.Conv3d(64, branch_out_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(branch_out_dim),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten()
            )
            self.branches.append(branch)
        
        # Spectral attention for each branch
        self.branch_attentions = nn.ModuleList([
            SpectralAttention3D(64, reduction=4) for _ in scales
        ])
        
        # Fusion layer
        fusion_dim = branch_out_dim * len(scales)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.6)
        )
        
        self.classifier = nn.Linear(128, n_classes)
        self.apply(self.weight_init)
        
        total_params = sum(p.numel() for p in self.parameters())
        print(f"[MultiScale3DCNN] Scales: {scales}, Params: {total_params:,}")
    
    def forward(self, x: torch.Tensor):
        """
        Args: 
            x: (B, 1, Bands, H, W) input cube
        """
        features = []
        
        for i, (scale, branch) in enumerate(zip(self.scales, self.branches)):
            # Resize spatial dimensions to scale
            if x.size(-1) != scale or x.size(-2) != scale:
                x_scaled = F.interpolate(
                    x, size=(x.size(2), scale, scale),
                    mode='trilinear', align_corners=False
                )
            else:
                x_scaled = x
            
            feat = branch(x_scaled)
            features.append(feat)
        
        # Concatenate multi-scale features
        fused = torch.cat(features, dim=1)
        fused = self.fusion(fused)
        logits = self.classifier(fused)
        
        return logits


# =============================================================================
# BASELINE MODELS FOR BENCHMARKING
# =============================================================================

class CNN2DBaseline(nn.Module):
    """
    2D CNN baseline for benchmarking against the 3D CNN.
    Treats all bands as channels of a 2D image.
    """
    
    def __init__(self, n_bands: int, n_classes: int, patch_size: int = 64):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(n_bands, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, n_classes)
        )
    
    def forward(self, x):
        # x: (B, 1, Bands, H, W) -> squeeze to (B, Bands, H, W) for 2D
        if x.dim() == 5:
            x = x.squeeze(1)
        x = self.features(x)
        return self.classifier(x)


# =============================================================================
# MODEL FACTORY
# =============================================================================

def build_model(config: dict):
    """
    Build model, optimizer, criterion, and scheduler from configuration.
    
    Compatible with DeepHyperX get_model() interface.
    
    Returns:
        model, optimizer, criterion, scheduler
    """
    model_cfg = config.get('model', {})
    training_cfg = config.get('training', {})
    dataset_cfg = config.get('dataset', {})
    
    n_bands = dataset_cfg.get('n_bands', 11)
    n_classes = dataset_cfg.get('n_classes', 4)
    patch_size = dataset_cfg.get('patch_size', 64)
    
    model_name = model_cfg.get('name', 'SpectralSpatial3DCNN')
    
    # Build model
    if model_name == 'SpectralSpatial3DCNN':
        model = SpectralSpatial3DCNN(
            n_bands=n_bands,
            n_classes=n_classes,
            patch_size=patch_size,
            block1_channels=model_cfg.get('block1_channels', 32),
            block2_channels=model_cfg.get('block2_channels', 64),
            block3_channels=model_cfg.get('block3_channels', 128),
            use_spectral_attention=model_cfg.get('use_spectral_attention', True),
            attention_reduction=model_cfg.get('attention_reduction', 4),
            use_residual=model_cfg.get('use_residual', True),
            fc1_size=model_cfg.get('fc1_size', 512),
            fc2_size=model_cfg.get('fc2_size', 256),
            dropout_rate=model_cfg.get('dropout_rate', 0.5)
        )
    elif model_name == 'MultiScale3DCNN':
        model = MultiScale3DCNN(
            n_bands=n_bands,
            n_classes=n_classes,
            scales=model_cfg.get('scales', [32, 64]),
            dropout_rate=model_cfg.get('dropout_rate', 0.5)
        )
    elif model_name == 'CNN2DBaseline':
        model = CNN2DBaseline(n_bands, n_classes, patch_size)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Device
    device_str = training_cfg.get('device', 'auto')
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)
    
    model = model.to(device)
    
    # Optimizer
    lr = training_cfg.get('learning_rate', 0.001)
    weight_decay = training_cfg.get('weight_decay', 0.0001)
    opt_name = training_cfg.get('optimizer', 'adamw')
    
    if opt_name == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                              weight_decay=weight_decay)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Loss function
    loss_name = training_cfg.get('loss', 'focal')
    
    if loss_name == 'focal':
        criterion = FocalLoss(
            alpha=training_cfg.get('focal_alpha', 0.25),
            gamma=training_cfg.get('focal_gamma', 2.0),
            label_smoothing=training_cfg.get('label_smoothing', 0.1)
        )
    elif loss_name == 'label_smoothing':
        criterion = LabelSmoothingCrossEntropy(
            smoothing=training_cfg.get('label_smoothing', 0.1)
        )
    elif loss_name == 'cross_entropy':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = FocalLoss()
    
    # Scheduler
    epochs = training_cfg.get('epochs', 100)
    scheduler_name = training_cfg.get('scheduler', 'cosine')
    warmup_epochs = training_cfg.get('warmup_epochs', 5)
    min_lr = training_cfg.get('min_lr', 1e-5)
    
    if scheduler_name == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=min_lr
        )
    elif scheduler_name == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.1, patience=10
        )
    elif scheduler_name == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.1
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )
    
    return model, optimizer, criterion, scheduler, device
