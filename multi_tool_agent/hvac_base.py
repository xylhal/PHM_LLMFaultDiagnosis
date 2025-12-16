import os
import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import json
from abc import ABC, abstractmethod

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('hvac_monitoring.log')
    ]
)
logger = logging.getLogger('hvac_monitoring')

class HVACMonitoringBase(ABC):
    """Base class for all HVAC monitoring approaches"""
    
    def __init__(self, data_dir="data/datasets", dataset_name="sensor_drift"):
        """Initialize the monitoring system with dataset paths"""
        self.data_dir = Path(data_dir)
        self.dataset_name = dataset_name
        self.sensor_data = None
        self.fault_truth = None
        self.drift_truth = None
        self.nl_summaries = None
        self.detection_history = {
            "drift": {},
            "fault": {}
        }
        
    def load_data(self):
        """Load all necessary data files"""
        # Construct file paths
        base_path = self.data_dir / self.dataset_name
        sensor_path = f"{base_path}_sensor_data.csv"
        fault_path = f"{base_path}_fault_truth.csv"
        drift_path = f"{base_path}_drift_truth.csv"
        summary_path = f"{base_path}_nl_summaries.csv"
        
        # Load data
        self.sensor_data = pd.read_csv(sensor_path)
        self.sensor_data['timestamp'] = pd.to_datetime(self.sensor_data['timestamp'])
        
        if Path(fault_path).exists():
            self.fault_truth = pd.read_csv(fault_path)
            self.fault_truth['timestamp'] = pd.to_datetime(self.fault_truth['timestamp'])
        
        if Path(drift_path).exists():
            self.drift_truth = pd.read_csv(drift_path)
            self.drift_truth['timestamp'] = pd.to_datetime(self.drift_truth['timestamp'])
        
        if Path(summary_path).exists():
            self.nl_summaries = pd.read_csv(summary_path)
            self.nl_summaries['start_time'] = pd.to_datetime(self.nl_summaries['start_time'])
            self.nl_summaries['end_time'] = pd.to_datetime(self.nl_summaries['end_time'])
        
        logger.info(f"Loaded dataset: {self.dataset_name}")
        logger.info(f"Sensor data shape: {self.sensor_data.shape}")
        
        return {
            "sensor_data": self.sensor_data,
            "fault_truth": self.fault_truth,
            "drift_truth": self.drift_truth,
            "nl_summaries": self.nl_summaries
        }
    
    def get_time_window(self, start_time, end_time=None, window_hours=1):
        """Get sensor data for a specific time window"""
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
        
        if end_time is None:
            end_time = start_time + timedelta(hours=window_hours)
        elif isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        
        window_data = self.sensor_data[
            (self.sensor_data['timestamp'] >= start_time) & 
            (self.sensor_data['timestamp'] <= end_time)
        ]
        
        return window_data
    
    def get_summary_for_window(self, start_time, end_time=None):
        """Get natural language summary for a time window if available"""
        if self.nl_summaries is None:
            return None
            
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
            
        if end_time is None:
            end_time = start_time
        elif isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        
        # Find summaries that overlap with the requested window
        matching_summaries = self.nl_summaries[
            ((self.nl_summaries['start_time'] <= end_time) & 
             (self.nl_summaries['end_time'] >= start_time))
        ]
        
        if matching_summaries.empty:
            return None
        
        return matching_summaries['summary'].iloc[0]
    
    def get_ground_truth(self, start_time, end_time=None, truth_type="drift"):
        """Get ground truth for drift or fault in a time window"""
        if truth_type == "drift" and self.drift_truth is None:
            return None
        if truth_type == "fault" and self.fault_truth is None:
            return None
            
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
            
        if end_time is None:
            end_time = start_time
        elif isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        
        truth_df = self.drift_truth if truth_type == "drift" else self.fault_truth
        
        # Find truth data that overlaps with the requested window
        window_truth = truth_df[
            (truth_df['timestamp'] >= start_time) & 
            (truth_df['timestamp'] <= end_time)
        ]
        
        if window_truth.empty:
            return None
        
        return window_truth
    
    def update_detection_history(self, detection_type, entity_id, prediction, confidence, ground_truth):
        """Update detection history with new prediction and ground truth"""
        if entity_id not in self.detection_history[detection_type]:
            self.detection_history[detection_type][entity_id] = {
                "correct": 0,
                "total": 0,
                "confidence_sum": 0
            }
        
        history = self.detection_history[detection_type][entity_id]
        history["total"] += 1
        
        # Check if prediction matches ground truth
        is_correct = (prediction == ground_truth)
        if is_correct:
            history["correct"] += 1
            
        history["confidence_sum"] += confidence
        
        # Calculate accuracy and average confidence
        accuracy = history["correct"] / history["total"]
        avg_confidence = history["confidence_sum"] / history["total"]
        
        logger.info(f"{detection_type.capitalize()} detection for {entity_id}:")
        logger.info(f"  Prediction: {prediction}, Ground truth: {ground_truth}, Correct: {is_correct}")
        logger.info(f"  Confidence: {confidence:.4f}")
        logger.info(f"  History: {history['correct']}/{history['total']} correct ({accuracy*100:.1f}%)")
        logger.info(f"  Avg confidence: {avg_confidence:.4f}")
        
        return {
            "is_correct": is_correct,
            "accuracy": accuracy,
            "avg_confidence": avg_confidence
        }
    
    def calibrate_confidence(self, raw_confidence, entity_id, detection_type):
        """Calibrate confidence based on historical accuracy"""
        if entity_id not in self.detection_history[detection_type]:
            return raw_confidence
            
        history = self.detection_history[detection_type][entity_id]
        
        # Only calibrate if we have enough history
        if history["total"] < 5:
            return raw_confidence
            
        historical_accuracy = history["correct"] / history["total"]
        avg_confidence = history["confidence_sum"] / history["total"]
        
        # Calibration factor: how well confidence matches accuracy
        calibration_factor = historical_accuracy / avg_confidence if avg_confidence > 0 else 1.0
        
        # Apply calibration with increasing weight as we get more data
        calibration_weight = min(0.8, history["total"] / 20)  # Max 80% weight
        adjusted_confidence = ((raw_confidence * (1 - calibration_weight)) + 
                              (raw_confidence * calibration_factor * calibration_weight))
        
        # Keep in valid range
        adjusted_confidence = max(0.1, min(0.95, adjusted_confidence))
        
        logger.info(f"Confidence calibration for {detection_type} - {entity_id}:")
        logger.info(f"  Raw: {raw_confidence:.4f} → Calibrated: {adjusted_confidence:.4f}")
        logger.info(f"  Calibration factor: {calibration_factor:.4f}, Weight: {calibration_weight:.4f}")
        
        return adjusted_confidence
    
    def print_calibration_summary(self):
        """Print a summary of detection accuracy and calibration"""
        print("\n========== CONFIDENCE CALIBRATION SUMMARY ==========")
        
        for detection_type, entities in self.detection_history.items():
            if entities:
                print(f"\n----- {detection_type.upper()} DETECTION CALIBRATION -----")
                print(f"{'Entity':<20} {'Accuracy':<10} {'Avg Conf':<10} {'Cal Error':<10} {'Samples':<10}")
                print("-" * 60)
                
                for entity_id, history in entities.items():
                    if history["total"] > 0:
                        accuracy = history["correct"] / history["total"] * 100
                        avg_confidence = history["confidence_sum"] / history["total"] * 100
                        calibration_error = abs(accuracy - avg_confidence)
                        print(f"{entity_id:<20} {accuracy:.1f}%      {avg_confidence:.1f}%      {calibration_error:.1f}%      {history['total']}")
        
        print("\n========== END OF CALIBRATION SUMMARY ==========")
    
    @abstractmethod
    async def run_monitoring_session(self, start_time=None, end_time=None):
        """Run a complete monitoring session"""
        pass 