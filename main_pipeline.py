# -*- coding: utf-8 -*-
"""
=============================================================================
ARC Multispectral UAV-UGV Plant Disease Detection System
Main Entry Point - Complete Pipeline
=============================================================================

This is the master script that runs the entire pipeline:
1. Data loading & preprocessing
2. 3D CNN model training
3. Comprehensive evaluation
4. UAV-UGV workflow demonstration
5. Real-time inference benchmarking
6. Edge deployment optimization
7. Performance report generation

Usage:
    python main_pipeline.py                    # Full pipeline
    python main_pipeline.py --mode train       # Training only
    python main_pipeline.py --mode evaluate    # Evaluation only
    python main_pipeline.py --mode workflow    # UAV-UGV workflow demo
    python main_pipeline.py --mode deploy      # Export for deployment
    python main_pipeline.py --mode benchmark   # Latency benchmark

Author: ARC Research Team
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
import cv2
import time
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_evaluate import (
    TrainingEngine, ModelEvaluator, BaselineBenchmark,
    ReportGenerator, load_config
)
from spectral_model import build_model
from dataset_loader import create_dataloaders
from inference_pipeline import (
    RealTimeInference, ModelOptimizer,
    generate_deployment_guide
)
from temporal_analysis import temporal_progression_model
from uav_ugv_workflow import UAVUGVWorkflow


def print_banner():
    """Print system banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════╗
║                                                                        ║
║   ARC MULTISPECTRAL UAV-UGV PLANT DISEASE DETECTION SYSTEM             ║
║   ─────────────────────────────────────────────────────────             ║
║                                                                        ║
║   DeepHyperX-Based 3D CNN Architecture                                 ║
║   Spectral-Spatial Learning with Attention Mechanism                   ║
║                                                                        ║
║   Features:                                                            ║
║   • 3D CNN with Spectral Attention & Residual Connections              ║
║   • Multi-Scale Feature Extraction                                     ║
║   • UAV-UGV Collaborative Workflow                                     ║
║   • Focal Loss with Label Smoothing                                    ║
║   • Real-Time Edge AI Deployment                                       ║
║   • Comprehensive Disease Intelligence Reporting                       ║
║                                                                        ║
║   Patent Claims: UAV-UGV Cooperative Detection, Spectral Attention,    ║
║   Multi-Resolution Fusion, Edge AI Precision Agriculture               ║
║                                                                        ║
╚══════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_training(config: dict):
    """Execute training pipeline."""
    print("\n" + "=" * 70)
    print("PHASE 1: DATA LOADING & MODEL TRAINING")
    print("=" * 70)
    
    # Create dataloaders
    data = create_dataloaders(config)
    train_loader = data['train']
    val_loader = data['val']
    test_loader = data['test']
    class_names = data['class_names']
    class_weights = data['class_weights']
    
    # Build model
    print("\n" + "=" * 70)
    print("BUILDING 3D CNN MODEL")
    print("=" * 70)
    model, optimizer, criterion, scheduler, device = build_model(config)
    
    # Set class weights
    if hasattr(criterion, 'weight') and criterion.weight is None:
        criterion.weight = class_weights.to(device)
    
    # Train
    engine = TrainingEngine(config)
    model = engine.train(
        model, optimizer, criterion, scheduler, device,
        train_loader, val_loader, class_names
    )
    
    return model, device, data, engine


def run_evaluation(model, device, data, config: dict):
    """Execute evaluation pipeline."""
    print("\n" + "=" * 70)
    print("PHASE 2: COMPREHENSIVE EVALUATION")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, config.get('paths', {}).get('output_dir', 'outputs'))
    
    evaluator = ModelEvaluator(config, output_dir)
    
    # Test set evaluation
    test_results = evaluator.evaluate(
        model, data['test'], device, data['class_names'], 'test'
    )
    
    # Validation set evaluation
    val_results = evaluator.evaluate(
        model, data['val'], device, data['class_names'], 'validation'
    )
    
    return test_results, val_results


def run_baselines(data, config: dict):
    """Run baseline benchmarks."""
    print("\n" + "=" * 70)
    print("PHASE 3: BASELINE BENCHMARKING")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, config.get('paths', {}).get('output_dir', 'outputs'))
    
    benchmark = BaselineBenchmark(config, output_dir)
    baseline_results = benchmark.run_baselines(
        data['train'], data['test'], data['class_names']
    )
    
    return baseline_results


def run_workflow_demo(model, device, config: dict):
    """Run UAV-UGV workflow demonstration."""
    print("\n" + "=" * 70)
    print("PHASE 4: UAV-UGV COLLABORATIVE WORKFLOW DEMO")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, config.get('paths', {}).get('output_dir', 'outputs'), 'workflow')
    
    workflow = UAVUGVWorkflow(model, device, config, output_dir)
    
    # Use a sample image from the test set
    test_img_dir = os.path.join(
        base_dir,
        config.get('paths', {}).get('test_images', 'Paddy_Dataset/test/images')
    )
    
    if os.path.exists(test_img_dir):
        image_files = sorted([
            f for f in os.listdir(test_img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        
        if image_files:
            # Process first few images
            for img_file in image_files[:3]:
                img_path = os.path.join(test_img_dir, img_file)
                image = cv2.imread(img_path)
                if image is not None:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    workflow.run_workflow(image, img_file)
        else:
            print("No test images found for workflow demo.")
    else:
        print(f"Test image directory not found: {test_img_dir}")


def run_deployment(model, device, config: dict):
    """Run edge deployment optimization."""
    print("\n" + "=" * 70)
    print("PHASE 5: EDGE DEPLOYMENT OPTIMIZATION")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    deploy_dir = os.path.join(base_dir, config.get('paths', {}).get('output_dir', 'outputs'), 'deployment')
    
    optimizer = ModelOptimizer(model, config, deploy_dir)
    results = optimizer.optimize_all()
    
    # Generate deployment guide
    generate_deployment_guide(config, deploy_dir)
    
    return results


def run_benchmark(model, device, config: dict):
    """Run inference latency benchmark."""
    print("\n" + "=" * 70)
    print("PHASE 6: INFERENCE LATENCY BENCHMARK")
    print("=" * 70)
    
    engine = RealTimeInference(model, device, config)
    results = engine.benchmark_latency(n_iterations=100)
    
    return results


def generate_final_report(test_results, baseline_results, history, config, class_names):
    """Generate final performance report."""
    print("\n" + "=" * 70)
    print("PHASE 7: FINAL REPORT GENERATION")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, config.get('paths', {}).get('output_dir', 'outputs'))
    
    report_gen = ReportGenerator(output_dir)
    report_gen.generate(test_results, baseline_results, history, config, class_names)


def run_temporal_analysis(model, device, config: dict):
    """
    Execute temporal disease progression modeling (Patent Claim 6).
    In simulation mode, it models spread over multiple weeks using test data.
    """
    print("\n" + "=" * 70)
    print("PHASE 8: TEMPORAL DISEASE PROGRESSION MODELING")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    temp_cfg = config.get('temporal', {})
    output_dir = os.path.join(base_dir, temp_cfg.get('output_dir', 'outputs/temporal'))

    temp_model = temporal_progression_model(config, output_dir)

    if temp_cfg.get('simulation_mode', True):
        print("[TEMPORAL] Running in simulation mode (3-week progression)...")
        
        # Load sample image
        test_img_dir = os.path.join(base_dir, config.get('paths', {}).get('test_images', 'Paddy_Dataset/test/images'))
        if not os.path.exists(test_img_dir):
            print("  [ERROR] Test images not found for temporal simulation.")
            return

        image_files = sorted([f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        if not image_files:
            print("  [ERROR] No images found for simulation.")
            return

        # Pick one image as the baseline for week 1
        img_path = os.path.join(test_img_dir, image_files[0])
        base_img = cv2.imread(img_path)
        base_img = cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB)

        # Initialize workflow for inference
        workflow = UAVUGVWorkflow(model, device, config, output_dir)
        
        num_weeks = temp_cfg.get('num_weeks', 3)
        spread_factor = temp_cfg.get('spread_factor', 1.5)
        
        base_date = datetime.now() - timedelta(days=7 * (num_weeks - 1))

        for week in range(num_weeks):
            current_date = base_date + timedelta(days=7 * week)
            print(f"\n[WEEK {week+1}] Processing scan for {current_date.strftime('%Y-%m-%d')}...")
            
            # For simulation, we modify the image slightly to simulate spread
            # In a real system, these would be actual scans from different dates
            sim_img = base_img.copy()
            if week > 0:
                # Artificial degradation/blur to simulate disease expansion
                k_size = int(3 * (week * spread_factor)) | 1
                sim_img = cv2.GaussianBlur(sim_img, (k_size, k_size), 0)
            
            # Run inference via workflow stages
            scan_results = workflow.scanner.scan_image(sim_img)
            stress_map = scan_results['stress_map']
            hotspots = workflow.scanner.detect_hotspots(stress_map)
            
            # Collect results for this timestamp
            disease_map = np.zeros_like(stress_map, dtype=np.uint8)
            severity_map = stress_map.copy()
            
            # Rough simulation of disease map from hotspots
            for h in hotspots:
                y, x = int(h.center_y), int(h.center_x)
                r = int(np.sqrt(h.area_pixels / np.pi) * (1.0 + week * 0.2))
                cv2.circle(disease_map, (x, y), r, week + 1, -1)

            temp_model.add_state(
                timestamp=current_date,
                disease_map=disease_map,
                severity_map=severity_map,
                hotspot_centers=[(h.center_x, h.center_y) for h in hotspots]
            )

        # Generate report and forecasts
        print("\n[TEMPORAL] Generating progression analytics...")
        report = temp_model.generate_progression_report()
        print(f"Temporal report saved to: {output_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="ARC Multispectral UAV-UGV Plant Disease Detection System"
    )
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'train', 'evaluate', 'workflow',
                                 'deploy', 'benchmark', 'temporal'],
                        help='Pipeline mode (default: full)')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration YAML')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint for evaluation/deployment')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--device', type=str, default=None,
                        help='Force device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Load configuration
    config = load_config(args.config)
    
    # Apply CLI overrides
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.device:
        config['training']['device'] = args.device
    
    print(f"Mode: {args.mode}")
    print(f"Device: {config.get('training', {}).get('device', 'auto')}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    
    if args.mode == 'full':
        # FULL PIPELINE
        model, device, data, engine = run_training(config)
        test_results, val_results = run_evaluation(model, device, data, config)
        baseline_results = run_baselines(data, config)
        run_workflow_demo(model, device, config)
        run_deployment(model, device, config)
        run_benchmark(model, device, config)
        run_temporal_analysis(model, device, config)
        generate_final_report(test_results, baseline_results, 
                             engine.history, config, data['class_names'])
    
    elif args.mode == 'train':
        model, device, data, engine = run_training(config)
        test_results, _ = run_evaluation(model, device, data, config)
    
    elif args.mode == 'evaluate':
        # Load from checkpoint
        data = create_dataloaders(config)
        model, _, _, _, device = build_model(config)
        
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded checkpoint: {args.checkpoint}")
        else:
            best_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                config.get('paths', {}).get('checkpoint_dir', 'checkpoints'),
                'best_model.pth'
            )
            if os.path.exists(best_path):
                checkpoint = torch.load(best_path, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded best checkpoint: {best_path}")
        
        run_evaluation(model, device, data, config)
        run_baselines(data, config)
    
    elif args.mode == 'workflow':
        model, _, _, _, device = build_model(config)
        
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        run_workflow_demo(model, device, config)
    
    elif args.mode == 'deploy':
        model, _, _, _, device = build_model(config)
        
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        run_deployment(model, device, config)
    
    elif args.mode == 'temporal':
        model, _, _, _, device = build_model(config)
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        run_temporal_analysis(model, device, config)
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"Output directory: {os.path.join(os.path.dirname(os.path.abspath(__file__)), config.get('paths', {}).get('output_dir', 'outputs'))}")


if __name__ == '__main__':
    main()
