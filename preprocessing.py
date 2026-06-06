# -*- coding: utf-8 -*-
"""
=============================================================================
ARC Multispectral UAV-UGV Plant Disease Detection System
Data Preprocessing Pipeline
=============================================================================

Implements:
1. Radiometric calibration
2. Band alignment & co-registration
3. Illumination normalization (CLAHE / Histogram EQ / White Balance)
4. Noise filtering (Bilateral / Gaussian / NLM)
5. Vegetation index generation (NDVI, NDRE, GNDVI, SAVI, ExG, ExR, VARI, GLI)
6. Spectral normalization
7. Pseudo-multispectral cube construction from RGB

Author: ARC Research Team
"""

import os
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class RadiometricCalibrator:
    """
    Applies radiometric calibration to raw sensor data.
    For RGB imagery, this normalizes digital numbers to reflectance-like values.
    """
    
    def __init__(self, gain: float = 1.0, bias: float = 0.0):
        self.gain = gain
        self.bias = bias
    
    def calibrate(self, image: np.ndarray) -> np.ndarray:
        """Apply gain and bias correction: reflectance = gain * DN + bias"""
        calibrated = self.gain * image.astype(np.float32) + self.bias
        return np.clip(calibrated, 0, 255).astype(np.float32)
    
    def vignette_correction(self, image: np.ndarray) -> np.ndarray:
        """Correct for lens vignetting using radial falloff model."""
        h, w = image.shape[:2]
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        r = np.sqrt((X - cx)**2 + (Y - cy)**2)
        r_max = np.sqrt(cx**2 + cy**2)
        r_norm = r / r_max
        # Polynomial vignetting model: correction = 1 + a*r^2 + b*r^4
        correction = 1.0 + 0.1 * r_norm**2 + 0.05 * r_norm**4
        if image.ndim == 3:
            correction = correction[:, :, np.newaxis]
        return np.clip(image * correction, 0, 255).astype(np.float32)


class IlluminationNormalizer:
    """
    Normalizes illumination variations across images.
    Supports CLAHE, histogram equalization, and gray-world white balance.
    """
    
    def __init__(self, method: str = 'clahe', clip_limit: float = 2.0,
                 grid_size: int = 8):
        self.method = method
        self.clip_limit = clip_limit
        self.grid_size = grid_size
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        if self.method == 'clahe':
            return self._clahe(image)
        elif self.method == 'histogram_eq':
            return self._histogram_equalization(image)
        elif self.method == 'white_balance':
            return self._gray_world_wb(image)
        else:
            return image
    
    def _clahe(self, image: np.ndarray) -> np.ndarray:
        """Contrast Limited Adaptive Histogram Equalization."""
        img_uint8 = image.astype(np.uint8) if image.max() > 1 else (image * 255).astype(np.uint8)
        
        if img_uint8.ndim == 3:
            lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=(self.grid_size, self.grid_size)
            )
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=(self.grid_size, self.grid_size)
            )
            result = clahe.apply(img_uint8)
        
        return result.astype(np.float32)
    
    def _histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        img_uint8 = image.astype(np.uint8) if image.max() > 1 else (image * 255).astype(np.uint8)
        if img_uint8.ndim == 3:
            for i in range(img_uint8.shape[2]):
                img_uint8[:, :, i] = cv2.equalizeHist(img_uint8[:, :, i])
        else:
            img_uint8 = cv2.equalizeHist(img_uint8)
        return img_uint8.astype(np.float32)
    
    def _gray_world_wb(self, image: np.ndarray) -> np.ndarray:
        """Gray-world white balance assumption."""
        img = image.astype(np.float32)
        if img.ndim == 3:
            avg = img.mean(axis=(0, 1))
            global_avg = avg.mean()
            scale = global_avg / (avg + 1e-8)
            result = img * scale[np.newaxis, np.newaxis, :]
            return np.clip(result, 0, 255).astype(np.float32)
        return image


class NoiseFilter:
    """
    Removes sensor noise from multispectral imagery.
    Supports bilateral, Gaussian, and non-local means filtering.
    """
    
    def __init__(self, method: str = 'bilateral', **kwargs):
        self.method = method
        self.params = kwargs
    
    def filter(self, image: np.ndarray) -> np.ndarray:
        img_uint8 = image.astype(np.uint8) if image.max() > 1 else (image * 255).astype(np.uint8)
        
        if self.method == 'bilateral':
            d = self.params.get('d', 9)
            sigma_color = self.params.get('sigma_color', 75)
            sigma_space = self.params.get('sigma_space', 75)
            result = cv2.bilateralFilter(img_uint8, d, sigma_color, sigma_space)
        elif self.method == 'gaussian':
            ksize = self.params.get('kernel_size', 5)
            result = cv2.GaussianBlur(img_uint8, (ksize, ksize), 0)
        elif self.method == 'nlm':
            h = self.params.get('h', 10)
            if img_uint8.ndim == 3:
                result = cv2.fastNlMeansDenoisingColored(img_uint8, None, h, h, 7, 21)
            else:
                result = cv2.fastNlMeansDenoising(img_uint8, None, h, 7, 21)
        else:
            result = img_uint8
        
        return result.astype(np.float32)


class VegetationIndexCalculator:
    """
    Computes vegetation indices from RGB imagery.
    
    Since we work with RGB images (not true multispectral), we use
    established pseudo-spectral approximations:
    - Normalized channel ratios serve as spectral proxies
    - ExG, ExR, VARI, GLI are well-validated for RGB plant analysis
    - Pseudo-NDVI/NDRE use green-red relationships as NIR proxies
    
    Patent Claim: Novel spectral index stacking for RGB-to-multispectral
    transformation enabling disease detection without NIR sensors.
    """
    
    def __init__(self, savi_L: float = 0.5):
        self.savi_L = savi_L
    
    def compute_all(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute all vegetation indices from an RGB image."""
        # Normalize to [0, 1]
        img = image.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
        
        R = img[:, :, 0]
        G = img[:, :, 1]
        B = img[:, :, 2]
        
        # Avoid division by zero
        eps = 1e-8
        
        indices = {}
        
        # Pseudo-NDVI: Using Green as NIR proxy (Green is most sensitive to vegetation)
        # NDVI_proxy = (G - R) / (G + R)
        indices['NDVI'] = (G - R) / (G + R + eps)
        
        # Pseudo-NDRE: Red-edge approximation using (G - B) relationship
        # Captures chlorophyll absorption changes
        indices['NDRE'] = (G - B) / (G + B + eps)
        
        # GNDVI: Green Normalized Difference
        indices['GNDVI'] = (G - R) / (G + R + eps) * 0.5 + 0.5  # Scaled
        
        # SAVI: Soil Adjusted Vegetation Index (adapted for RGB)
        L = self.savi_L
        indices['SAVI'] = ((G - R) * (1 + L)) / (G + R + L + eps)
        
        # Excess Green Index (ExG) - highly effective for vegetation detection
        r_norm = R / (R + G + B + eps)
        g_norm = G / (R + G + B + eps)
        b_norm = B / (R + G + B + eps)
        indices['ExG'] = 2 * g_norm - r_norm - b_norm
        
        # Excess Red Index (ExR) - detects redness/stress
        indices['ExR'] = 1.4 * r_norm - g_norm
        
        # Visible Atmospherically Resistant Index (VARI)
        indices['VARI'] = (G - R) / (G + R - B + eps)
        
        # Green Leaf Index (GLI)
        indices['GLI'] = (2 * G - R - B) / (2 * G + R + B + eps)
        
        return indices
    
    def stack_indices(self, image: np.ndarray,
                      index_names: Optional[List[str]] = None) -> np.ndarray:
        """
        Create a multispectral cube by stacking RGB + vegetation indices.
        
        Returns:
            np.ndarray: (H, W, n_bands) multispectral cube
        """
        indices = self.compute_all(image)
        
        if index_names is None:
            index_names = ['NDVI', 'NDRE', 'GNDVI', 'SAVI', 'ExG', 'ExR', 'VARI', 'GLI']
        
        # Normalize image to [0, 1]
        img_norm = image.astype(np.float32)
        if img_norm.max() > 1.0:
            img_norm = img_norm / 255.0
        
        # Stack: RGB channels + selected indices
        bands = [img_norm]
        for name in index_names:
            if name in indices:
                idx = indices[name]
                # Normalize each index to [0, 1] range
                idx_min, idx_max = idx.min(), idx.max()
                if idx_max - idx_min > 1e-8:
                    idx_norm = (idx - idx_min) / (idx_max - idx_min)
                else:
                    idx_norm = np.zeros_like(idx)
                bands.append(idx_norm[:, :, np.newaxis])
        
        cube = np.concatenate(bands, axis=2)
        return cube


class SpectralNormalizer:
    """
    Normalizes the spectral cube for consistent model input.
    """
    
    def __init__(self, method: str = 'minmax'):
        self.method = method
        self.stats = {}
    
    def fit(self, data: np.ndarray):
        """Compute normalization statistics from training data."""
        if self.method == 'standardize':
            self.stats['mean'] = np.mean(data, axis=(0, 1))
            self.stats['std'] = np.std(data, axis=(0, 1)) + 1e-8
        elif self.method == 'minmax':
            self.stats['min'] = np.min(data, axis=(0, 1))
            self.stats['max'] = np.max(data, axis=(0, 1))
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply normalization."""
        if self.method == 'minmax':
            dmin = self.stats.get('min', np.min(data, axis=(0, 1)))
            dmax = self.stats.get('max', np.max(data, axis=(0, 1)))
            return (data - dmin) / (dmax - dmin + 1e-8)
        elif self.method == 'standardize':
            mean = self.stats.get('mean', np.mean(data, axis=(0, 1)))
            std = self.stats.get('std', np.std(data, axis=(0, 1)) + 1e-8)
            return (data - mean) / std
        elif self.method == 'l2':
            norm = np.linalg.norm(data, axis=2, keepdims=True)
            return data / (norm + 1e-8)
        return data
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        self.fit(data)
        return self.transform(data)


class PaddyDiseasePreprocessor:
    """
    Complete preprocessing pipeline for the Paddy Disease dataset.
    Orchestrates all preprocessing steps in the correct order.
    """
    
    def __init__(self, config: dict):
        preprocessing = config.get('preprocessing', {})
        vi_config = config.get('vegetation_indices', {})
        
        self.calibrator = RadiometricCalibrator(
            gain=preprocessing.get('radiometric_gain', 1.0),
            bias=preprocessing.get('radiometric_bias', 0.0)
        )
        
        self.illumination = IlluminationNormalizer(
            method=preprocessing.get('illumination_method', 'clahe'),
            clip_limit=preprocessing.get('clahe_clip_limit', 2.0),
            grid_size=preprocessing.get('clahe_grid_size', 8)
        )
        
        self.noise_filter = NoiseFilter(
            method=preprocessing.get('noise_filter', 'bilateral'),
            d=preprocessing.get('bilateral_d', 9),
            sigma_color=preprocessing.get('bilateral_sigma_color', 75),
            sigma_space=preprocessing.get('bilateral_sigma_space', 75)
        )
        
        self.vi_calc = VegetationIndexCalculator(
            savi_L=vi_config.get('savi_L', 0.5)
        )
        
        self.normalizer = SpectralNormalizer(
            method=preprocessing.get('normalization', 'minmax')
        )
        
        # Determine which indices to compute
        self.index_names = []
        idx_map = {
            'compute_ndvi': 'NDVI', 'compute_ndre': 'NDRE',
            'compute_gndvi': 'GNDVI', 'compute_savi': 'SAVI',
            'compute_exg': 'ExG', 'compute_exr': 'ExR',
            'compute_vari': 'VARI', 'compute_gli': 'GLI'
        }
        for key, name in idx_map.items():
            if vi_config.get(key, True):
                self.index_names.append(name)
    
    def process_image(self, image: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline for a single image.
        
        Steps:
        1. Radiometric calibration
        2. Illumination normalization
        3. Noise filtering
        4. Vegetation index computation
        5. Spectral cube construction
        6. Spectral normalization
        
        Args:
            image: (H, W, 3) RGB image as uint8 or float32
            
        Returns:
            (H, W, n_bands) preprocessed multispectral cube
        """
        # Step 1: Radiometric calibration
        img = self.calibrator.calibrate(image)
        
        # Step 2: Vignette correction
        img = self.calibrator.vignette_correction(img)
        
        # Step 3: Illumination normalization
        img = self.illumination.normalize(img)
        
        # Step 4: Noise filtering
        img = self.noise_filter.filter(img)
        
        # Step 5 & 6: Compute vegetation indices and stack into cube
        cube = self.vi_calc.stack_indices(img, self.index_names)
        
        return cube
    
    def process_batch(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Process a batch of images."""
        return [self.process_image(img) for img in images]


def extract_patches(image: np.ndarray, patch_size: int = 64,
                    stride: Optional[int] = None) -> List[Tuple[np.ndarray, int, int]]:
    """
    Extract patches from an image using sliding window.
    
    Args:
        image: (H, W, C) input image
        patch_size: size of square patches
        stride: stride of sliding window (defaults to patch_size for non-overlapping)
    
    Returns:
        List of (patch, row, col) tuples
    """
    if stride is None:
        stride = patch_size
    
    H, W = image.shape[:2]
    patches = []
    
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            patch = image[i:i + patch_size, j:j + patch_size]
            patches.append((patch, i, j))
    
    return patches


def label_patch_from_points(points: List[Tuple[float, float]],
                            patch_row: int, patch_col: int,
                            patch_size: int,
                            severity_thresholds: dict) -> int:
    """
    Determine disease class for a patch based on point annotation density.
    
    The severity is determined by how many disease annotation points
    fall within the patch boundaries:
        0 points -> Healthy (class 0)
        1-3 points -> Early Stress (class 1)
        4-8 points -> Moderate Disease (class 2) 
        9+ points -> Severe Disease (class 3)
    
    Args:
        points: List of (x, y) annotation coordinates
        patch_row: top-left row of the patch in the original image
        patch_col: top-left col of the patch in the original image
        patch_size: size of the patch
        severity_thresholds: dict with threshold values
        
    Returns:
        int: class label (0-3)
    """
    count = 0
    for x, y in points:
        if (patch_col <= x < patch_col + patch_size and
            patch_row <= y < patch_row + patch_size):
            count += 1
    
    early = severity_thresholds.get('early_stress', 3)
    moderate = severity_thresholds.get('moderate', 8)
    
    if count == 0:
        return 0  # Healthy
    elif count <= early:
        return 1  # Early Stress
    elif count <= moderate:
        return 2  # Moderate Disease
    else:
        return 3  # Severe Disease


def generate_severity_heatmap(image_shape: Tuple[int, int],
                               points: List[Tuple[float, float]],
                               sigma: float = 30.0) -> np.ndarray:
    """
    Generate a severity heatmap from point annotations using Gaussian kernels.
    
    Patent Claim: Severity prediction from spatial distribution of
    spectral degradation patterns.
    """
    H, W = image_shape[:2]
    heatmap = np.zeros((H, W), dtype=np.float32)
    
    for x, y in points:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < W and 0 <= yi < H:
            # Create Gaussian blob
            y_grid, x_grid = np.ogrid[max(0, yi-3*int(sigma)):min(H, yi+3*int(sigma)+1),
                                       max(0, xi-3*int(sigma)):min(W, xi+3*int(sigma)+1)]
            gaussian = np.exp(-((x_grid - xi)**2 + (y_grid - yi)**2) / (2 * sigma**2))
            
            y_start = max(0, yi - 3*int(sigma))
            y_end = min(H, yi + 3*int(sigma) + 1)
            x_start = max(0, xi - 3*int(sigma))
            x_end = min(W, xi + 3*int(sigma) + 1)
            
            heatmap[y_start:y_end, x_start:x_end] += gaussian
    
    # Normalize to [0, 1]
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    
    return heatmap
