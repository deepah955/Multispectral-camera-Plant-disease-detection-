# -*- coding: utf-8 -*-
"""
=============================================================================
ARC Multispectral UAV-UGV Plant Disease Detection System
Temporal Disease Progression Modeling (Patent Claim 6)
=============================================================================

This module implements temporal analysis of disease spread across multiple
timestamps. It models the velocity and acceleration of disease progression
to provide actionable forecasts for farmers.

Features:
1. Spatiotemporal state tracking
2. Disease spread velocity estimation
3. Future risk forecasting (Time-to-Threshold)
4. Dynamic susceptibility mapping

Author: ARC Research Team
"""

import os
import numpy as np
import cv2
import json
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

@dataclass
class field_timestamp_state:
    """Represents the state of a field at a specific point in time."""
    timestamp: datetime
    disease_map: np.ndarray  # Classification map (0-3)
    severity_map: np.ndarray  # Continuous severity (0-1)
    hotspot_centers: List[Tuple[float, float]]
    infected_area_ratio: float  # Percentage of field infected
    mean_severity: float

class temporal_progression_model:
    """
    Models the temporal evolution of plant diseases.
    
    Patent Claim 6: Temporal disease progression modeling based on
    multi-temporal spectral-spatial feature extraction.
    """
    
    def __init__(self, config: dict, output_dir: str):
        self.config = config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.states: List[field_timestamp_state] = []
        self.class_names = config.get('dataset', {}).get('class_names', 
            ['Healthy', 'Early_Stress', 'Moderate_Disease', 'Severe_Disease'])

    def add_state(self, timestamp: datetime, disease_map: np.ndarray, 
                  severity_map: np.ndarray, hotspot_centers: List[Tuple[float, float]]):
        """Add a new temporal observation of the field."""
        # Calculate heuristics
        infected_mask = disease_map > 0
        ratio = np.sum(infected_mask) / disease_map.size
        mean_sev = np.mean(severity_map)
        
        state = field_timestamp_state(
            timestamp=timestamp,
            disease_map=disease_map,
            severity_map=severity_map,
            hotspot_centers=hotspot_centers,
            infected_area_ratio=float(ratio),
            mean_severity=float(mean_sev)
        )
        self.states.append(state)
        # Sort states by time
        self.states.sort(key=lambda x: x.timestamp)
        
        print(f"[TEMPORAL] Added state for {timestamp.strftime('%Y-%m-%d')}")
        print(f"  Infected Area: {ratio*100:.2f}% | Mean Severity: {mean_sev:.4f}")

    def analyze_spread_rate(self) -> Dict:
        """
        Calculate the velocity and acceleration of disease spread.
        Requires at least 2 timestamps.
        """
        if len(self.states) < 2:
            return {"status": "error", "message": "Need at least 2 timestamps for analysis"}
        
        results = {
            "timestamps": [],
            "daily_spread_velocity": [],  # Area ratio change per day
            "severity_increase_rate": [], # Severity change per day
            "total_progression": {}
        }
        
        for i in range(1, len(self.states)):
            s1 = self.states[i-1]
            s2 = self.states[i]
            
            delta_days = (s2.timestamp - s1.timestamp).days
            if delta_days == 0: delta_days = 0.0001
            
            v_area = (s2.infected_area_ratio - s1.infected_area_ratio) / delta_days
            v_sev = (s2.mean_severity - s1.mean_severity) / delta_days
            
            results["timestamps"].append(s2.timestamp.isoformat())
            results["daily_spread_velocity"].append(float(v_area))
            results["severity_increase_rate"].append(float(v_sev))
        
        # Calculate overall stats
        first = self.states[0]
        last = self.states[-1]
        total_days = (last.timestamp - first.timestamp).days
        if total_days > 0:
            avg_v = (last.infected_area_ratio - first.infected_area_ratio) / total_days
            results["total_progression"] = {
                "period_days": total_days,
                "avg_daily_spread": float(avg_v),
                "total_area_increase": float(last.infected_area_ratio - first.infected_area_ratio)
            }
        
        return results

    def predict_future_state(self, days_ahead: int = 7) -> Dict:
        """
        Forecast the field state in 'n' days based on current trajectory.
        
        Returns:
        Predicted infected area ratio and risk level.
        """
        if len(self.states) < 2:
            return {"status": "error", "message": "Insufficient data for forecasting"}
        
        analysis = self.analyze_spread_rate()
        avg_v = analysis["total_progression"]["avg_daily_spread"]
        
        current_ratio = self.states[-1].infected_area_ratio
        predicted_ratio = np.clip(current_ratio + (avg_v * days_ahead), 0, 1)
        
        # Estimate "Time to 50% Infection"
        if avg_v > 0:
            days_to_50 = (0.5 - current_ratio) / avg_v
            days_to_100 = (1.0 - current_ratio) / avg_v
        else:
            days_to_50 = float('inf')
            days_to_100 = float('inf')
            
        forecast = {
            "forecast_date": (self.states[-1].timestamp + timedelta(days=days_ahead)).strftime('%Y-%m-%d'),
            "predicted_infected_area": float(predicted_ratio),
            "estimated_days_to_critical_threshold": float(days_to_50) if days_to_50 > 0 else 0,
            "estimated_days_to_total_infection": float(days_to_100) if days_to_100 > 0 else 0,
            "risk_trend": "Increasing" if avg_v > 0.001 else "Stable" if avg_v > -0.001 else "Decreasing"
        }
        
        return forecast

    def generate_progression_report(self) -> str:
        """Generate a text-based temporal analysis report for the farmer."""
        if not self.states:
            return "No temporal data available."
            
        analysis = self.analyze_spread_rate()
        forecast = self.predict_future_state(7)
        
        report = []
        report.append("=" * 70)
        report.append("TEMPORAL DISEASE PROGRESSION REPORT")
        report.append("=" * 70)
        report.append(f"Analysis Period: {self.states[0].timestamp.strftime('%Y-%m-%d')} to {self.states[-1].timestamp.strftime('%Y-%m-%d')}")
        report.append(f"Number of Scans: {len(self.states)}")
        report.append("-" * 40)
        
        report.append("\n1. HISTORICAL PROGRESSION")
        for state in self.states:
            report.append(f"  [{state.timestamp.strftime('%Y-%m-%d')}] Infected Area: {state.infected_area_ratio*100:.2f}%, Severity: {state.mean_severity:.4f}")
            
        if "total_progression" in analysis:
            tp = analysis["total_progression"]
            report.append(f"\n2. SPREAD DYNAMICS")
            report.append(f"  Average daily spread velocity: {tp['avg_daily_spread']*100:.2f}% of field per day")
            report.append(f"  Total infection increase: {tp['total_area_increase']*100:.2f}%")
            
        if "status" not in forecast:
            report.append(f"\n3. 7-DAY FORECAST")
            report.append(f"  Predicted infection by {forecast['forecast_date']}: {forecast['predicted_infected_area']*100:.2f}%")
            report.append(f"  Risk Trend: {forecast['risk_trend']}")
            
            if forecast['estimated_days_to_critical_threshold'] < 30:
                report.append(f"  CRITICAL WARNING: 50% infection threshold may be reached in {forecast['estimated_days_to_critical_threshold']:.1f} days")
            else:
                report.append(f"  Threshold Estimate: 50% infection predicted in >30 days")
                
        # Generate recommendations based on trend
        report.append(f"\n4. ACTIONABLE RECOMMENDATIONS")
        if forecast.get('risk_trend') == "Increasing":
            report.append("  [HIGH PRIORITY] Apply preemptive fungicide to currently healthy neighboring zones.")
            report.append("  [HIGH PRIORITY] Schedule next high-resolution UGV scan within 48 hours.")
        elif forecast.get('risk_trend') == "Stable":
            report.append("  [MEDIUM PRIORITY] Maintain current treatment protocol.")
            report.append("  [MEDIUM PRIORITY] Analyze if recent irrigation/weather is contributing to disease persistence.")
        else:
            report.append("  [LOW PRIORITY] Current treatment is effective. Continue standard monitoring.")

        report_text = "\n".join(report)
        
        # Save to file
        report_path = os.path.join(self.output_dir, 'temporal_progression_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
            
        # Also save JSON for API/Integration
        json_path = os.path.join(self.output_dir, 'temporal_data.json')
        
        # Prepare JSON-safe historical data (exclude large arrays)
        historical_json = []
        for s in self.states:
            historical_json.append({
                "timestamp": s.timestamp.isoformat(),
                "infected_area_ratio": s.infected_area_ratio,
                "mean_severity": s.mean_severity,
                "hotspot_count": len(s.hotspot_centers)
            })

        with open(json_path, 'w', encoding='utf-8') as f:
            data = {
                "historical": historical_json,
                "analysis": analysis,
                "forecast": forecast
            }
            # Custom encoder for numpy/datetime
            def custom_handler(obj):
                if isinstance(obj, datetime):
                    return obj.isoformat()
                if isinstance(obj, (np.integer, np.int64)):
                    return int(obj)
                if isinstance(obj, (np.floating, np.float64)):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return str(obj)
                
            json.dump(data, f, indent=2, default=custom_handler)
            
        return report_text

    def find_newly_infected_zones(self) -> np.ndarray:
        """
        Identify areas that turned from healthy to infected between last two scans.
        Useful for localizing the font of infection.
        """
        if len(self.states) < 2:
            return np.zeros_like(self.states[0].disease_map)
            
        s1 = self.states[-2]
        s2 = self.states[-1]
        
        # Resize s1 to s2 shape if needed (robustness)
        d1 = s1.disease_map
        d2 = s2.disease_map
        if d1.shape != d2.shape:
            d1 = cv2.resize(d1, (d2.shape[1], d2.shape[0]), interpolation=cv2.INTER_NEAREST)
            
        # Newly infected: Was 0 (Healthy), now > 0
        newly_infected = (d1 == 0) & (d2 > 0)
        return newly_infected.astype(np.uint8) * 255
