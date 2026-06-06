# -*- coding: utf-8 -*-
"""
=============================================================================
ARC Multispectral UAV-UGV Plant Disease Detection System
Dataset Loader for Paddy Disease Detection
=============================================================================

Implements:
- PaddyDiseaseDataset: PyTorch dataset for training/validation/testing
- Data augmentation: rotation, flip, brightness, spectral noise, mixup, cutmix
- Stratified splitting with class balancing
- Multi-scale patch extraction
- Integration with DeepHyperX framework patterns

Author: ARC Research Team
"""

import os
import cv2
import numpy as np
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader, WeightedRandomSampler
from typing import Tuple, List, Dict, Optional
from PIL import Image
import random
from sklearn.model_selection import StratifiedKFold, train_test_split
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

from preprocessing import (
    PaddyDiseasePreprocessor,
    extract_patches,
    label_patch_from_points,
    VegetationIndexCalculator,
    SpectralNormalizer
)


def parse_label_file(label_path: str) -> List[Tuple[float, float]]:
    """
    Parse a label file containing point annotations.
    Each line: x_coord y_coord
    
    Returns:
        List of (x, y) coordinate tuples
    """
    points = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        x, y = float(parts[0]), float(parts[1])
                        points.append((x, y))
    return points


class PaddyPatchDataset(data.Dataset):
    """
    PyTorch Dataset for paddy disease detection using patch-based training.
    
    Each sample is a patch extracted from the original image, with class
    label determined by the density of disease point annotations within
    the patch boundaries.
    
    Compatible with DeepHyperX HyperX dataset interface.
    """
    
    def __init__(self, image_dir: str, label_dir: str, config: dict,
                 patch_size: int = 64, stride: int = 32,
                 augmentation: bool = True, split: str = 'train',
                 preprocessor: Optional[PaddyDiseasePreprocessor] = None):
        """
        Args:
            image_dir: path to directory containing images
            label_dir: path to directory containing label files
            config: configuration dictionary
            patch_size: size of patches to extract
            stride: stride for sliding window extraction
            augmentation: whether to apply data augmentation
            split: 'train', 'val', or 'test'
            preprocessor: optional preprocessor instance (shared across splits)
        """
        super().__init__()
        
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.config = config
        self.patch_size = patch_size
        self.stride = stride
        self.augmentation = augmentation and (split == 'train')
        self.split = split
        
        self.preprocessor = preprocessor or PaddyDiseasePreprocessor(config)
        self.vi_calc = VegetationIndexCalculator(
            savi_L=config.get('vegetation_indices', {}).get('savi_L', 0.5)
        )
        
        # Dataset configuration
        dataset_cfg = config.get('dataset', {})
        self.severity_thresholds = dataset_cfg.get('severity_thresholds', {
            'healthy': 0, 'early_stress': 3, 'moderate': 8, 'severe': 100
        })
        self.n_classes = dataset_cfg.get('n_classes', 4)
        self.class_names = dataset_cfg.get('class_names', 
            ['Healthy', 'Early_Stress', 'Moderate_Disease', 'Severe_Disease'])
        
        # Augmentation config
        aug_cfg = config.get('training', {}).get('augmentation', {})
        self.flip = aug_cfg.get('random_flip', True)
        self.rotation = aug_cfg.get('random_rotation', True)
        self.rotation_degrees = aug_cfg.get('rotation_degrees', 30)
        self.brightness_var = aug_cfg.get('brightness_variation', 0.2)
        self.spectral_noise_std = aug_cfg.get('spectral_noise', 0.05)
        self.use_mixup = aug_cfg.get('use_mixup', True)
        self.mixup_alpha = aug_cfg.get('mixup_alpha', 0.2)
        self.use_cutmix = aug_cfg.get('use_cutmix', True) 
        self.cutmix_alpha = aug_cfg.get('cutmix_alpha', 1.0)
        
        # For DeepHyperX compatibility
        self.name = "PaddyDisease"
        self.ignored_labels = []
        
        # Load and prepare all patches
        self.patches = []
        self.labels = []
        self._prepare_dataset()
        
        print(f"[{split.upper()}] Loaded {len(self.patches)} patches")
        label_counts = Counter(self.labels)
        for cls_id, count in sorted(label_counts.items()):
            cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"Class_{cls_id}"
            print(f"  {cls_name}: {count} patches ({100*count/len(self.labels):.1f}%)")
    
    def _prepare_dataset(self):
        """Load images, extract patches, and assign labels."""
        image_files = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff'))
        ])
        
        for img_file in image_files:
            img_path = os.path.join(self.image_dir, img_file)
            
            # Find corresponding label file
            base_name = os.path.splitext(img_file)[0]
            label_file = base_name + '.txt'
            label_path = os.path.join(self.label_dir, label_file)
            
            # Load image
            try:
                image = cv2.imread(img_path)
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            except Exception:
                continue
            
            # Parse annotations
            points = parse_label_file(label_path)
            
            # Preprocess to multispectral cube
            cube = self.preprocessor.process_image(image)
            
            # Extract patches
            patches = extract_patches(cube, self.patch_size, self.stride)
            
            for patch, row, col in patches:
                label = label_patch_from_points(
                    points, row, col, self.patch_size,
                    self.severity_thresholds
                )
                self.patches.append(patch)
                self.labels.append(label)
    
    def __len__(self) -> int:
        return len(self.patches)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        patch = self.patches[idx].copy()
        label = self.labels[idx]
        
        # Apply augmentation
        if self.augmentation:
            patch = self._augment(patch)
        
        # Convert to tensor: (C, H, W) for 2D or (1, C, H, W) for 3D CNN
        patch = patch.astype(np.float32)
        
        # Transpose from (H, W, C) to (C, H, W)
        patch = np.transpose(patch, (2, 0, 1))
        
        # Add channel dimension for 3D CNN: (1, Bands, H, W)
        patch = patch[np.newaxis, :, :, :]
        
        tensor = torch.from_numpy(patch).float()
        
        return tensor, label
    
    def _augment(self, patch: np.ndarray) -> np.ndarray:
        """Apply data augmentation to a patch."""
        # Random horizontal flip
        if self.flip and random.random() > 0.5:
            patch = np.flip(patch, axis=1).copy()
        
        # Random vertical flip
        if self.flip and random.random() > 0.5:
            patch = np.flip(patch, axis=0).copy()
        
        # Random rotation (90° increments for speed)
        if self.rotation and random.random() > 0.5:
            k = random.randint(1, 3)
            patch = np.rot90(patch, k=k, axes=(0, 1)).copy()
        
        # Random continuous rotation
        if self.rotation and random.random() > 0.7:
            angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
            h, w = patch.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            # Rotate each band separately
            rotated = np.zeros_like(patch)
            for c in range(patch.shape[2]):
                rotated[:, :, c] = cv2.warpAffine(patch[:, :, c], M, (w, h),
                                                    borderMode=cv2.BORDER_REFLECT)
            patch = rotated
        
        # Brightness variation (on RGB channels only)
        if self.brightness_var > 0 and random.random() > 0.5:
            factor = 1.0 + random.uniform(-self.brightness_var, self.brightness_var)
            patch[:, :, :3] = np.clip(patch[:, :, :3] * factor, 0, 1)
        
        # Spectral noise injection
        if self.spectral_noise_std > 0 and random.random() > 0.5:
            noise = np.random.normal(0, self.spectral_noise_std, patch.shape)
            patch = np.clip(patch + noise, 0, 1)
        
        return patch.astype(np.float32)
    
    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse frequency class weights for balancing."""
        counts = Counter(self.labels)
        total = len(self.labels)
        # Always use configured n_classes so weight tensor matches model output
        n_classes = self.n_classes
        weights = torch.ones(n_classes)  # default weight 1.0 for missing classes
        for cls_id, count in counts.items():
            if cls_id < n_classes:
                weights[cls_id] = total / (n_classes * count + 1e-8)
        return weights
    
    def get_sampler(self) -> WeightedRandomSampler:
        """Create a weighted random sampler for balanced training."""
        counts = Counter(self.labels)
        total = len(self.labels)
        class_weights = {cls: total / count for cls, count in counts.items()}
        sample_weights = [class_weights[label] for label in self.labels]
        return WeightedRandomSampler(sample_weights, num_samples=len(self.labels),
                                      replacement=True)


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """
    Mixup augmentation: creates virtual training examples by linearly 
    interpolating pairs of samples and their labels.
    
    Args:
        x: input batch
        y: labels batch
        alpha: Beta distribution parameter
    
    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    """
    CutMix augmentation: cuts and pastes patches among training images.
    
    Args:
        x: input batch (B, 1, C, H, W) 
        y: labels batch
        alpha: Beta distribution parameter
    
    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    # Get spatial dimensions
    if x.dim() == 5:  # (B, 1, C, H, W)
        _, _, _, H, W = x.shape
    else:  # (B, C, H, W)
        _, _, H, W = x.shape
    
    # Random bounding box
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    
    mixed_x = x.clone()
    if x.dim() == 5:
        mixed_x[:, :, :, y1:y2, x1:x2] = x[index, :, :, y1:y2, x1:x2]
    else:
        mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    
    # Adjust lambda based on actual area
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def create_dataloaders(config: dict) -> Dict[str, DataLoader]:
    """
    Create training, validation, and test dataloaders.
    
    Implements:
    - 70/15/15 or 80/10/10 split
    - Stratified splitting
    - Class-balanced sampling
    
    Returns:
        Dict with 'train', 'val', 'test' DataLoader objects
    """
    paths = config.get('paths', {})
    dataset_cfg = config.get('dataset', {})
    training_cfg = config.get('training', {})
    
    # Base directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    train_img_dir = os.path.join(base_dir, paths.get('train_images', 'Paddy_Dataset/train/images'))
    train_lbl_dir = os.path.join(base_dir, paths.get('train_labels', 'Paddy_Dataset/train/labels'))
    test_img_dir = os.path.join(base_dir, paths.get('test_images', 'Paddy_Dataset/test/images'))
    test_lbl_dir = os.path.join(base_dir, paths.get('test_labels', 'Paddy_Dataset/test/labels'))
    
    patch_size = dataset_cfg.get('patch_size', 64)
    val_split = dataset_cfg.get('val_split', 0.15)
    batch_size = training_cfg.get('batch_size', 32)
    num_workers = dataset_cfg.get('num_workers', 4)
    
    # Shared preprocessor
    preprocessor = PaddyDiseasePreprocessor(config)
    
    # Create full training dataset
    print("=" * 70)
    print("LOADING TRAINING DATASET")
    print("=" * 70)
    full_train_dataset = PaddyPatchDataset(
        train_img_dir, train_lbl_dir, config,
        patch_size=patch_size,
        stride=patch_size // 2,  # 50% overlap for more training data
        augmentation=False,  # Will apply augmentation after split
        split='full_train',
        preprocessor=preprocessor
    )
    
    # Stratified train/val split
    all_labels = np.array(full_train_dataset.labels)
    all_indices = np.arange(len(all_labels))
    
    # Handle rare classes: stratify requires at least 2 samples per class. 
    # If any class has fewer than 2 samples, merge those into the nearest 
    # populated class so stratification can proceed.
    label_counts = Counter(all_labels)
    rare_classes = [cls for cls, count in label_counts.items() if count < 2]
    
    stratify_labels = all_labels.copy()
    if rare_classes:
        # Find the populated classes sorted by label id
        populated = sorted([cls for cls, cnt in label_counts.items() if cnt >= 2])
        for rare_cls in rare_classes:
            # Merge into nearest populated class (by class id)
            if populated:
                nearest = min(populated, key=lambda c: abs(c - rare_cls))
            else:
                nearest = 0
            print(f"  [WARN] Class {rare_cls} has {label_counts[rare_cls]} sample(s) "
                  f"— merging into class {nearest} for stratification only")
            stratify_labels[stratify_labels == rare_cls] = nearest
    
    try:
        train_indices, val_indices = train_test_split(
            all_indices, test_size=val_split,
            stratify=stratify_labels, random_state=42
        )
    except ValueError:
        # Final fallback: non-stratified split
        print("  [WARN] Stratified split failed, using random split")
        train_indices, val_indices = train_test_split(
            all_indices, test_size=val_split, random_state=42
        )
    
    # Create train subset with augmentation
    train_dataset = _SubsetDataset(full_train_dataset, train_indices, augmentation=True)
    val_dataset = _SubsetDataset(full_train_dataset, val_indices, augmentation=False)
    
    print(f"\nTrain: {len(train_dataset)} | Val: {len(val_dataset)}")
    
    # Create test dataset
    print("\n" + "=" * 70)
    print("LOADING TEST DATASET")
    print("=" * 70)
    test_dataset = PaddyPatchDataset(
        test_img_dir, test_lbl_dir, config,
        patch_size=patch_size,
        stride=patch_size,  # Non-overlapping for test
        augmentation=False,
        split='test',
        preprocessor=preprocessor
    )
    
    # Create balanced sampler for training
    train_sampler = train_dataset.get_sampler()
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader,
        'train_dataset': train_dataset,
        'val_dataset': val_dataset,
        'test_dataset': test_dataset,
        'class_weights': full_train_dataset.get_class_weights(),
        'class_names': full_train_dataset.class_names
    }


class _SubsetDataset(data.Dataset):
    """Subset wrapper that optionally adds augmentation."""
    
    def __init__(self, parent_dataset: PaddyPatchDataset,
                 indices: np.ndarray, augmentation: bool = False):
        self.parent = parent_dataset
        self.indices = indices
        self.augmentation = augmentation
        self.labels = [parent_dataset.labels[i] for i in indices]
        self.name = parent_dataset.name
        self.ignored_labels = parent_dataset.ignored_labels
        self.class_names = parent_dataset.class_names
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        patch = self.parent.patches[real_idx].copy()
        label = self.parent.labels[real_idx]
        
        if self.augmentation:
            patch = self.parent._augment(patch)
        
        patch = patch.astype(np.float32)
        patch = np.transpose(patch, (2, 0, 1))
        patch = patch[np.newaxis, :, :, :]
        tensor = torch.from_numpy(patch).float()
        
        return tensor, label
    
    def get_sampler(self):
        """Create weighted sampler for this subset."""
        counts = Counter(self.labels)
        total = len(self.labels)
        class_weights = {cls: total / count for cls, count in counts.items()}
        sample_weights = [class_weights[label] for label in self.labels]
        return WeightedRandomSampler(sample_weights, num_samples=len(self.labels),
                                      replacement=True)
    
    def get_class_weights(self):
        counts = Counter(self.labels)
        total = len(self.labels)
        # Always use parent's n_classes so weight tensor matches model output
        n_classes = self.parent.n_classes
        weights = torch.ones(n_classes)  # default weight 1.0 for missing classes
        for cls_id, count in counts.items():
            if cls_id < n_classes:
                weights[cls_id] = total / (n_classes * count + 1e-8)
        return weights


def create_kfold_dataloaders(config: dict, n_folds: int = 5):
    """
    Create K-fold cross validation dataloaders.
    
    Yields:
        (fold_idx, train_loader, val_loader) for each fold
    """
    paths = config.get('paths', {})
    dataset_cfg = config.get('dataset', {})
    training_cfg = config.get('training', {})
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_img_dir = os.path.join(base_dir, paths.get('train_images', 'Paddy_Dataset/train/images'))
    train_lbl_dir = os.path.join(base_dir, paths.get('train_labels', 'Paddy_Dataset/train/labels'))
    
    patch_size = dataset_cfg.get('patch_size', 64)
    batch_size = training_cfg.get('batch_size', 32)
    num_workers = dataset_cfg.get('num_workers', 4)
    
    preprocessor = PaddyDiseasePreprocessor(config)
    
    full_dataset = PaddyPatchDataset(
        train_img_dir, train_lbl_dir, config,
        patch_size=patch_size, stride=patch_size // 2,
        augmentation=False, split='kfold_full',
        preprocessor=preprocessor
    )
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    all_labels = np.array(full_dataset.labels)
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(all_labels)), all_labels)):
        train_subset = _SubsetDataset(full_dataset, train_idx, augmentation=True)
        val_subset = _SubsetDataset(full_dataset, val_idx, augmentation=False)
        
        train_sampler = train_subset.get_sampler()
        
        train_loader = DataLoader(
            train_subset, batch_size=batch_size,
            sampler=train_sampler, num_workers=num_workers,
            pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_subset, batch_size=batch_size,
            shuffle=False, num_workers=num_workers,
            pin_memory=True
        )
        
        yield fold_idx, train_loader, val_loader
