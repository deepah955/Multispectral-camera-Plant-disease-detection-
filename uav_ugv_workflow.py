# -*- coding: utf-8 -*-
"""
=============================================================================
ARC Multispectral UAV-UGV Plant Disease Detection System
UAV-UGV Collaborative Workflow Engine
=============================================================================

Patent Claims Addressed:
1. UAV-UGV cooperative disease detection workflow (Claim 1)
2. Spectral-spatial early stress detection using red-edge shift (Claim 2)
5. Multi-resolution fusion (canopy + leaf level) (Claim 5)
6. Temporal disease progression modeling (Claim 6)
7. Edge AI real-time precision agriculture system (Claim 7)

Workflow Stages:
Stage 1: UAV Scan -> Generate NDVI/NDRE stress maps
Stage 2: Smart Hotspot Selection -> Rank zones by stress probability
Stage 3: UGV Deployment -> Navigate to hotspots
Stage 4: 3D CNN Inference -> Confirm disease + classify severity
Stage 5: Field Intelligence Output -> Maps, alerts, recommendations

Author: ARC Research Team
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import json
from dataclasses import dataclass, field, asdict
from collections import defaultdict

from preprocessing import (
    PaddyDiseasePreprocessor,
    VegetationIndexCalculator,
    generate_severity_heatmap
)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Hotspot:
    """Represents a detected stress hotspot from UAV scanning."""
    id: int
    center_x: float  # pixel coordinates or GPS
    center_y: float
    area_pixels: int
    mean_ndvi: float
    mean_ndre: float
    stress_score: float  # 0-1, higher = more stressed
    priority_rank: int = 0
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    verified: bool = False
    disease_class: Optional[str] = None
    severity: Optional[float] = None
    confidence: Optional[float] = None


@dataclass
class DiseaseDetection:
    """Represents a confirmed disease detection from UGV verification."""
    hotspot_id: int
    disease_class: str
    severity: float  # 0-1
    confidence: float  # 0-1
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    timestamp: str = ""
    treatment_recommendation: str = ""


@dataclass
class FieldReport:
    """Complete field intelligence report."""
    timestamp: str
    total_area_scanned: float  # in pixel units or m^2
    hotspots_detected: int
    hotspots_verified: int
    disease_distribution: Dict[str, int] = field(default_factory=dict)
    severity_distribution: Dict[str, int] = field(default_factory=dict)
    treatment_zones: List[Dict] = field(default_factory=list)
    risk_assessment: str = ""


# =============================================================================
# STAGE 1: UAV SCANNING
# =============================================================================

class UAVScanner:
    """
    Processes UAV canopy-level imagery to detect stress hotspots.
    
    Generates NDVI/NDRE stress maps and identifies regions 
    requiring ground-level verification.
    """
    
    def __init__(self, config: dict):
        uav_cfg = config.get('uav_ugv', {}).get('uav', {})
        self.stress_threshold_ndvi = uav_cfg.get('stress_threshold_ndvi', 0.4)
        self.stress_threshold_ndre = uav_cfg.get('stress_threshold_ndre', 0.3)
        self.min_area = uav_cfg.get('hotspot_min_area_m2', 5.0)
        self.max_hotspots = uav_cfg.get('max_hotspots', 20)
        
        self.vi_calc = VegetationIndexCalculator()
    
    def scan_image(self, image: np.ndarray) -> Dict:
        """
        Process a UAV canopy image to generate stress maps.
        
        Patent Claim 2: Spectral-spatial early stress detection 
        using red-edge shift approximation from RGB.
        
        Args:
            image: (H, W, 3) RGB image from UAV
            
        Returns:
            Dictionary with stress maps and statistics
        """
        indices = self.vi_calc.compute_all(image)
        
        ndvi = indices['NDVI']
        ndre = indices['NDRE']
        gndvi = indices['GNDVI']
        exg = indices['ExG']
        
        # Compute composite stress map
        # Lower NDVI and NDRE indicate vegetation stress
        stress_ndvi = 1.0 - np.clip((ndvi + 1) / 2, 0, 1)  # Normalize from [-1,1] to [0,1]
        stress_ndre = 1.0 - np.clip((ndre + 1) / 2, 0, 1)
        
        # Excess Red indicates stress/disease symptoms
        exr = indices['ExR']
        stress_exr = np.clip(exr, 0, 1)
        
        # Composite stress score (weighted combination)
        stress_map = (0.35 * stress_ndvi + 
                      0.30 * stress_ndre + 
                      0.20 * stress_exr +
                      0.15 * (1.0 - np.clip(exg, 0, 1)))
        
        # Normalize to [0, 1]
        stress_min, stress_max = stress_map.min(), stress_map.max()
        if stress_max - stress_min > 1e-8:
            stress_map = (stress_map - stress_min) / (stress_max - stress_min)
        
        return {
            'ndvi': ndvi,
            'ndre': ndre,
            'gndvi': gndvi,
            'exg': exg,
            'stress_map': stress_map,
            'stress_ndvi': stress_ndvi,
            'stress_ndre': stress_ndre
        }
    
    def detect_hotspots(self, stress_map: np.ndarray,
                        adaptive_threshold: bool = True) -> List[Hotspot]:
        """
        Detect stress hotspots from the stress map.
        
        Uses adaptive thresholding and connected component analysis
        to identify spatially coherent stressed regions.
        """
        # Threshold to binary
        if adaptive_threshold:
            # Use Otsu's method for adaptive threshold
            stress_uint8 = (stress_map * 255).astype(np.uint8)
            _, binary = cv2.threshold(stress_uint8, 0, 255, 
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Also apply minimum threshold
            min_mask = stress_map > 0.5
            binary = binary.astype(bool) & min_mask
        else:
            binary = stress_map > self.stress_threshold_ndvi
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary_uint8 = binary.astype(np.uint8) * 255
        binary_uint8 = cv2.morphologyEx(binary_uint8, cv2.MORPH_CLOSE, kernel)
        binary_uint8 = cv2.morphologyEx(binary_uint8, cv2.MORPH_OPEN, kernel)
        
        # Connected component analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_uint8, connectivity=8
        )
        
        hotspots = []
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            
            if area < self.min_area:
                continue
            
            cx, cy = centroids[i]
            
            # Compute mean stress in this region
            mask = labels == i
            mean_stress = stress_map[mask].mean()
            
            hotspot = Hotspot(
                id=len(hotspots),
                center_x=float(cx),
                center_y=float(cy),
                area_pixels=int(area),
                mean_ndvi=float(mean_stress),  # Will be updated with actual NDVI
                mean_ndre=float(mean_stress),
                stress_score=float(mean_stress)
            )
            hotspots.append(hotspot)
        
        # Sort by stress score (highest first)
        hotspots.sort(key=lambda h: h.stress_score, reverse=True)
        
        # Limit max hotspots
        hotspots = hotspots[:self.max_hotspots]
        
        # Assign priority ranks
        for rank, hotspot in enumerate(hotspots):
            hotspot.priority_rank = rank + 1
        
        return hotspots


# =============================================================================
# STAGE 2: SMART HOTSPOT SELECTION
# =============================================================================

class HotspotRanker:
    """
    Rank and prioritize hotspots for UGV verification.
    
    Uses weighted scoring considering:
    - Stress intensity
    - Region area
    - Spatial proximity to other hotspots (clustering indicates spread)
    """
    
    def __init__(self, config: dict):
        priority_cfg = config.get('uav_ugv', {}).get('priority', {})
        self.stress_weight = priority_cfg.get('stress_weight', 0.4)
        self.area_weight = priority_cfg.get('area_weight', 0.3)
        self.proximity_weight = priority_cfg.get('proximity_weight', 0.3)
    
    def rank_hotspots(self, hotspots: List[Hotspot]) -> List[Hotspot]:
        """
        Rank hotspots using weighted multi-criteria scoring.
        """
        if not hotspots:
            return []
        
        # Normalize scores
        max_stress = max(h.stress_score for h in hotspots)
        max_area = max(h.area_pixels for h in hotspots)
        
        for hotspot in hotspots:
            # Stress score (normalized)
            stress_norm = hotspot.stress_score / (max_stress + 1e-8)
            
            # Area score (normalized, larger = higher priority)
            area_norm = hotspot.area_pixels / (max_area + 1e-8)
            
            # Proximity score (distance to nearest other hotspot)
            min_dist = float('inf')
            for other in hotspots:
                if other.id != hotspot.id:
                    dist = np.sqrt((hotspot.center_x - other.center_x)**2 + 
                                   (hotspot.center_y - other.center_y)**2)
                    min_dist = min(min_dist, dist)
            
            if min_dist == float('inf'):
                proximity_norm = 0.5
            else:
                # Closer hotspots get higher priority (clustering)
                proximity_norm = 1.0 / (1.0 + min_dist / 100.0)
            
            # Weighted composite score
            hotspot.stress_score = (
                self.stress_weight * stress_norm +
                self.area_weight * area_norm +
                self.proximity_weight * proximity_norm
            )
        
        # Re-rank
        hotspots.sort(key=lambda h: h.stress_score, reverse=True)
        for rank, hotspot in enumerate(hotspots):
            hotspot.priority_rank = rank + 1
        
        return hotspots


# =============================================================================
# STAGE 3 & 4: UGV VERIFICATION + 3D CNN INFERENCE
# =============================================================================

class UGVVerifier:
    """
    Simulates UGV verification process using 3D CNN inference.
    
    In production, this would interface with the UGV navigation system.
    For this implementation, it processes high-resolution patches from
    the same images around hotspot locations.
    """
    
    def __init__(self, model, device, config: dict, preprocessor=None):
        self.model = model
        self.device = device
        self.config = config
        
        ugv_cfg = config.get('uav_ugv', {}).get('ugv', {})
        self.confidence_threshold = ugv_cfg.get('verification_confidence', 0.85)
        
        dataset_cfg = config.get('dataset', {})
        self.patch_size = dataset_cfg.get('patch_size', 64)
        self.class_names = dataset_cfg.get('class_names', 
            ['Healthy', 'Early_Stress', 'Moderate_Disease', 'Severe_Disease'])
        self.n_bands = dataset_cfg.get('n_bands', 11)
        
        self.preprocessor = preprocessor or PaddyDiseasePreprocessor(config)
        
        # Treatment recommendations database
        self.treatments = {
            'Healthy': 'No treatment required. Continue regular monitoring.',
            'Early_Stress': (
                'Apply foliar micronutrient spray. '
                'Increase irrigation monitoring. '
                'Schedule follow-up scan in 3-5 days.'
            ),
            'Moderate_Disease': (
                'Apply targeted fungicide/bactericide treatment. '
                'Isolate affected zone if possible. '
                'Increase monitoring frequency to daily. '
                'Consider soil analysis for root causes.'
            ),
            'Severe_Disease': (
                'URGENT: Apply emergency disease management protocol. '
                'Full-strength fungicide application recommended. '
                'Quarantine affected zone to prevent spread. '
                'Consider removal of severely infected plants. '
                'Daily monitoring required.'
            )
        }
    
    def verify_hotspot(self, image: np.ndarray, hotspot: Hotspot) -> DiseaseDetection:
        """
        Verify a hotspot by running 3D CNN inference on the patch
        centered around the hotspot location.
        """
        # Extract patch around hotspot
        cx, cy = int(hotspot.center_x), int(hotspot.center_y)
        half = self.patch_size // 2
        
        H, W = image.shape[:2]
        y1 = max(0, cy - half)
        y2 = min(H, cy + half)
        x1 = max(0, cx - half)
        x2 = min(W, cx + half)
        
        patch = image[y1:y2, x1:x2]
        
        # Resize to exact patch size if needed
        if patch.shape[0] != self.patch_size or patch.shape[1] != self.patch_size:
            patch = cv2.resize(patch, (self.patch_size, self.patch_size))
        
        # Preprocess
        cube = self.preprocessor.process_image(patch)
        
        # Convert to tensor: (1, 1, Bands, H, W)
        cube_tensor = torch.from_numpy(
            cube.transpose(2, 0, 1)[np.newaxis, np.newaxis, :, :, :].astype(np.float32)
        ).to(self.device)
        
        # Inference
        self.model.eval()
        with torch.no_grad():
            output = self.model(cube_tensor)
            if isinstance(output, tuple):
                output = output[0]
            
            probs = F.softmax(output, dim=1).cpu().numpy()[0]
            predicted_class = int(np.argmax(probs))
            confidence = float(probs[predicted_class])
        
        disease_class = self.class_names[predicted_class]
        severity = predicted_class / (len(self.class_names) - 1)  # Normalize to [0, 1]
        
        # Create detection record
        detection = DiseaseDetection(
            hotspot_id=hotspot.id,
            disease_class=disease_class,
            severity=severity,
            confidence=confidence,
            class_probabilities={
                self.class_names[i]: float(probs[i]) 
                for i in range(min(len(self.class_names), len(probs)))
            },
            timestamp=datetime.now().isoformat(),
            treatment_recommendation=self.treatments.get(disease_class, '')
        )
        
        # Update hotspot
        hotspot.verified = True
        hotspot.disease_class = disease_class
        hotspot.severity = severity
        hotspot.confidence = confidence
        
        return detection


# =============================================================================
# STAGE 5: FIELD INTELLIGENCE OUTPUT
# =============================================================================

class FieldIntelligence:
    """
    Generates comprehensive field intelligence outputs.
    
    Outputs:
    - Disease classification map
    - Severity heatmap
    - GPS-tagged infection zones
    - Treatment priority zones
    - Progression risk alerts
    """
    
    def __init__(self, config: dict, output_dir: str):
        self.config = config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.class_names = config.get('dataset', {}).get('class_names',
            ['Healthy', 'Early_Stress', 'Moderate_Disease', 'Severe_Disease'])
        
        # Color scheme for disease classes
        self.class_colors = {
            'Healthy': '#27ae60',
            'Early_Stress': '#f1c40f',
            'Moderate_Disease': '#e67e22',
            'Severe_Disease': '#e74c3c'
        }
    
    def generate_disease_map(self, image: np.ndarray,
                              hotspots: List[Hotspot],
                              detections: List[DiseaseDetection],
                              stress_map: np.ndarray) -> str:
        """Generate disease classification overlay map."""
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle('ARC Disease Detection - Field Intelligence Report',
                     fontsize=18, fontweight='bold', y=0.98)
        
        # 1. Original image with hotspots
        ax = axes[0, 0]
        if image.max() > 1:
            display_img = image.astype(np.float32) / 255.0
        else:
            display_img = image
        ax.imshow(display_img)
        
        for hotspot in hotspots:
            color = '#ff0000' if not hotspot.verified else self.class_colors.get(
                hotspot.disease_class, '#ffffff')
            circle = Circle((hotspot.center_x, hotspot.center_y), 
                           radius=max(15, np.sqrt(hotspot.area_pixels / np.pi)),
                           fill=False, color=color, linewidth=2)
            ax.add_patch(circle)
            ax.text(hotspot.center_x + 10, hotspot.center_y - 10,
                   f'#{hotspot.priority_rank}', color=color, fontsize=8,
                   fontweight='bold', bbox=dict(boxstyle='round,pad=0.2',
                                                 facecolor='black', alpha=0.7))
        
        ax.set_title('Hotspot Detection Map', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        # 2. Stress heatmap
        ax = axes[0, 1]
        stress_cmap = LinearSegmentedColormap.from_list(
            'stress', ['#27ae60', '#f1c40f', '#e67e22', '#e74c3c'])
        im = ax.imshow(stress_map, cmap=stress_cmap, vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label='Stress Score', shrink=0.8)
        ax.set_title('Vegetation Stress Heatmap', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        # 3. Disease classification results
        ax = axes[1, 0]
        if detections:
            classes = [d.disease_class for d in detections]
            class_counts = {c: classes.count(c) for c in set(classes)}
            
            colors = [self.class_colors.get(c, '#95a5a6') for c in class_counts.keys()]
            bars = ax.bar(class_counts.keys(), class_counts.values(), color=colors,
                         edgecolor='white', linewidth=2)
            
            for bar, count in zip(bars, class_counts.values()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                       str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)
            
            ax.set_title('Disease Classification Distribution', fontsize=14, fontweight='bold')
            ax.set_ylabel('Number of Zones', fontsize=12)
        else:
            ax.text(0.5, 0.5, 'No detections', ha='center', va='center',
                   fontsize=14, transform=ax.transAxes)
            ax.set_title('Disease Classification', fontsize=14)
        
        # 4. Severity histogram
        ax = axes[1, 1]
        if detections:
            severities = [d.severity for d in detections]
            confidences = [d.confidence for d in detections]
            
            ax.scatter(severities, confidences, c=[self.class_colors.get(d.disease_class, '#95a5a6') 
                                                      for d in detections],
                      s=100, edgecolors='black', linewidth=1, alpha=0.8)
            ax.set_xlabel('Severity Score', fontsize=12)
            ax.set_ylabel('Confidence', fontsize=12)
            ax.set_title('Severity vs Confidence', fontsize=14, fontweight='bold')
            ax.set_xlim(-0.1, 1.1)
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0.85, color='red', linestyle='--', alpha=0.5, label='Confidence threshold')
            ax.legend()
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                   fontsize=14, transform=ax.transAxes)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        path = os.path.join(self.output_dir, 'disease_intelligence_map.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return path
    
    def generate_treatment_report(self, hotspots: List[Hotspot],
                                   detections: List[DiseaseDetection]) -> FieldReport:
        """Generate comprehensive field treatment report."""
        
        # Disease distribution
        disease_dist = defaultdict(int)
        severity_dist = {'Low': 0, 'Medium': 0, 'High': 0, 'Critical': 0}
        
        treatment_zones = []
        
        for detection in detections:
            disease_dist[detection.disease_class] += 1
            
            if detection.severity < 0.25:
                severity_dist['Low'] += 1
            elif detection.severity < 0.5:
                severity_dist['Medium'] += 1
            elif detection.severity < 0.75:
                severity_dist['High'] += 1
            else:
                severity_dist['Critical'] += 1
            
            treatment_zones.append({
                'hotspot_id': detection.hotspot_id,
                'disease': detection.disease_class,
                'severity': detection.severity,
                'confidence': detection.confidence,
                'treatment': detection.treatment_recommendation,
                'priority': 'URGENT' if detection.severity > 0.75 else 
                           'HIGH' if detection.severity > 0.5 else 
                           'MEDIUM' if detection.severity > 0.25 else 'LOW'
            })
        
        # Risk assessment
        severe_count = disease_dist.get('Severe_Disease', 0)
        moderate_count = disease_dist.get('Moderate_Disease', 0)
        total = len(detections) if detections else 1
        
        if severe_count / total > 0.3:
            risk = "CRITICAL - Immediate intervention required"
        elif (severe_count + moderate_count) / total > 0.5:
            risk = "HIGH - Urgent treatment needed within 24-48 hours"
        elif moderate_count / total > 0.3:
            risk = "MODERATE - Treatment recommended within 1 week"
        else:
            risk = "LOW - Continue regular monitoring"
        
        report = FieldReport(
            timestamp=datetime.now().isoformat(),
            total_area_scanned=sum(h.area_pixels for h in hotspots),
            hotspots_detected=len(hotspots),
            hotspots_verified=len(detections),
            disease_distribution=dict(disease_dist),
            severity_distribution=severity_dist,
            treatment_zones=treatment_zones,
            risk_assessment=risk
        )
        
        # Save report
        report_path = os.path.join(self.output_dir, 'field_report.json')
        with open(report_path, 'w') as f:
            json.dump(asdict(report), f, indent=2)
        
        # Print summary
        print("\n" + "=" * 70)
        print("FIELD INTELLIGENCE REPORT")
        print("=" * 70)
        print(f"Timestamp: {report.timestamp}")
        print(f"Hotspots Detected: {report.hotspots_detected}")
        print(f"Hotspots Verified: {report.hotspots_verified}")
        print(f"\nDisease Distribution:")
        for disease, count in report.disease_distribution.items():
            print(f"  {disease}: {count} zones")
        print(f"\nSeverity Distribution:")
        for level, count in report.severity_distribution.items():
            print(f"  {level}: {count}")
        print(f"\nRisk Assessment: {report.risk_assessment}")
        print(f"\nTreatment Priority Zones:")
        for zone in sorted(treatment_zones, key=lambda z: z['severity'], reverse=True)[:5]:
            print(f"  Hotspot #{zone['hotspot_id']}: {zone['disease']} "
                  f"(Severity: {zone['severity']:.2f}, Priority: {zone['priority']})")
        print(f"\nReport saved to {report_path}")
        
        return report


# =============================================================================
# COMPLETE WORKFLOW ORCHESTRATOR
# =============================================================================

class UAVUGVWorkflow:
    """
    Orchestrates the complete UAV-UGV collaborative disease detection workflow.
    
    Patent Claim 1: UAV-UGV cooperative disease detection workflow
    """
    
    def __init__(self, model, device, config: dict, output_dir: str):
        self.model = model
        self.device = device
        self.config = config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.preprocessor = PaddyDiseasePreprocessor(config)
        self.scanner = UAVScanner(config)
        self.ranker = HotspotRanker(config)
        self.verifier = UGVVerifier(model, device, config, self.preprocessor)
        self.intelligence = FieldIntelligence(config, output_dir)
    
    def run_workflow(self, image: np.ndarray, 
                     image_name: str = "field_scan") -> FieldReport:
        """
        Execute the complete UAV-UGV workflow on an image.
        
        Args:
            image: (H, W, 3) RGB image (simulating UAV capture)
            image_name: identifier for the scan
            
        Returns:
            FieldReport with complete analysis
        """
        print("\n" + "=" * 70)
        print(f"UAV-UGV COLLABORATIVE WORKFLOW: {image_name}")
        print("=" * 70)
        
        # Stage 1: UAV Scan
        print("\n🛸 Stage 1: UAV Scanning...")
        scan_results = self.scanner.scan_image(image)
        stress_map = scan_results['stress_map']
        print(f"  Stress map generated: shape={stress_map.shape}")
        print(f"  Mean stress: {stress_map.mean():.4f}")
        print(f"  Max stress: {stress_map.max():.4f}")
        
        # Stage 2: Hotspot Detection & Ranking
        print("\n📍 Stage 2: Hotspot Detection & Ranking...")
        hotspots = self.scanner.detect_hotspots(stress_map)
        hotspots = self.ranker.rank_hotspots(hotspots)
        print(f"  Hotspots detected: {len(hotspots)}")
        for h in hotspots[:5]:
            print(f"    #{h.priority_rank}: pos=({h.center_x:.0f}, {h.center_y:.0f}), "
                  f"score={h.stress_score:.3f}, area={h.area_pixels}px")
        
        # Stage 3 & 4: UGV Verification + 3D CNN Inference
        print("\n🚜 Stage 3-4: UGV Verification + 3D CNN Inference...")
        detections = []
        for hotspot in hotspots:
            detection = self.verifier.verify_hotspot(image, hotspot)
            detections.append(detection)
            print(f"  Hotspot #{hotspot.priority_rank}: {detection.disease_class} "
                  f"(conf={detection.confidence:.3f}, sev={detection.severity:.2f})")
        
        # Stage 5: Field Intelligence Output
        print("\n📊 Stage 5: Generating Field Intelligence...")
        
        # Disease map
        map_path = self.intelligence.generate_disease_map(
            image, hotspots, detections, stress_map
        )
        print(f"  Disease map saved: {map_path}")
        
        # Treatment report
        report = self.intelligence.generate_treatment_report(hotspots, detections)
        
        return report
    
    def run_batch_workflow(self, image_dir: str, max_images: int = 10) -> List[FieldReport]:
        """Run workflow on multiple images from a directory."""
        image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])[:max_images]
        
        reports = []
        for img_file in image_files:
            img_path = os.path.join(image_dir, img_file)
            image = cv2.imread(img_path)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            report = self.run_workflow(image, img_file)
            reports.append(report)
        
        return reports
