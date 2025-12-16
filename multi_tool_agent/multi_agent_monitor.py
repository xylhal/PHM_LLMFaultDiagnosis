import os
import asyncio
import pandas as pd
from datetime import datetime, timedelta
import json
import argparse
from pathlib import Path
import openai
from pydantic import BaseModel
from hvac_base import HVACMonitoringBase, logger
import matplotlib.pyplot as plt

class DriftSchema(BaseModel):
    key_observation: str
    has_drift: bool
    confidence: float
    explanation: str

class FaultSchema(BaseModel):
    key_observation: str
    has_fault: bool
    confidence: float
    explanation: str

class MultiAgentHVACMonitor(HVACMonitoringBase):
    """Multi-agent system that monitors HVAC sensors and faults using specialized LLM agents"""
    
    def __init__(self, data_dir="data/datasets", dataset_name="complex_short", use_summaries=True, use_calibration=False, model="gpt-4.1-nano"):
        """Initialize the monitoring system
        
        Args:
            data_dir: Directory containing dataset files
            dataset_name: Name of the dataset to use
            use_summaries: Whether to include expert summaries in prompts
            use_calibration: Whether to use confidence calibration
            model: Model to use for analysis
        """
        super().__init__(data_dir, dataset_name)
        
        # Store configuration options
        self.use_summaries = use_summaries
        self.use_calibration = use_calibration
        self.model = model
        logger.info(f"Initialized multi-agent HVAC monitor with model: {self.model}")
        
        self.openai_client = openai.AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
    
    def _get_system_instruction(self):
        """Get the system instruction for the agent"""
        return """
        You are an expert HVAC monitoring system analyst. Your job is to analyze sensor data from HVAC systems
        to detect potential issues such as sensor drift and system faults.
        
        When analyzing sensor data:
        1. Look for unusual patterns or trends in the data
        2. Consider relationships between different sensors
        3. Provide clear, concise explanations for your conclusions
        4. Express your confidence level in your assessment
        
        Common sensor drift patterns:
        - Gradual increase or decrease in readings over time
        - Sudden offsets that persist
        
        Common HVAC fault patterns:
        - Refrigerant leak: Decreasing suction pressure, reduced cooling output
        - Compressor failure: High discharge pressure, low cooling output
        - Blocked filter: Reduced airflow rate, increased temperature differential
        
        Always provide your confidence level as a percentage between 0-100%.
        """
    
    async def _call_specialized_agent(self, message, schema):
        """Call a specialized agent with a message and return the response"""
        try:
            # Call the OpenAI API directly
            response = await self.openai_client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_instruction()},
                    {"role": "user", "content": message}
                ],
                temperature=0.0,
                response_format=schema
            )
            
            # Extract the response text
            return response.choices[0].message.parsed
            
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {e}")
            return f"Error generating response: {str(e)}"
    
    def get_window_statistics(self, window_data, sensor_id=None):
        """Generate summary statistics for the window data"""
        if sensor_id:
            # For drift detection - only one sensor
            data = window_data[['timestamp', sensor_id]]
            stats = data[sensor_id].describe().to_dict()
            
            # Add trend information
            if len(data) > 1:
                first_half = data[sensor_id].iloc[:len(data)//2].mean()
                second_half = data[sensor_id].iloc[len(data)//2:].mean()
                stats['trend'] = second_half - first_half
                stats['percent_change'] = ((second_half - first_half) / first_half) * 100 if first_half != 0 else 0
            else:
                stats['trend'] = 0
                stats['percent_change'] = 0
                
            return f"""
            Statistics for {sensor_id}:
            - Min: {stats['min']:.2f}
            - Max: {stats['max']:.2f}
            - Mean: {stats['mean']:.2f}
            - Std Dev: {stats['std']:.2f}
            - 25th percentile: {stats['25%']:.2f}
            - Median: {stats['50%']:.2f}
            - 75th percentile: {stats['75%']:.2f}
            - Trend (change from first half to second half): {stats['trend']:.2f} ({stats['percent_change']:.2f}%)
            """
        else:
            # For fault detection - all sensors
            stats_dict = {}
            for col in window_data.columns:
                if col != 'timestamp':
                    stats_dict[col] = window_data[col].describe().to_dict()
                    
                    # Add trend information
                    if len(window_data) > 1:
                        first_half = window_data[col].iloc[:len(window_data)//2].mean()
                        second_half = window_data[col].iloc[len(window_data)//2:].mean()
                        stats_dict[col]['trend'] = second_half - first_half
                        stats_dict[col]['percent_change'] = ((second_half - first_half) / first_half) * 100 if first_half != 0 else 0
                    else:
                        stats_dict[col]['trend'] = 0
                        stats_dict[col]['percent_change'] = 0
            
            # Format the statistics as a string
            stats_str = "Window Statistics Summary:\n"
            for sensor, stats in stats_dict.items():
                stats_str += f"""
                {sensor}:
                - Min: {stats['min']:.2f}
                - Max: {stats['max']:.2f}
                - Mean: {stats['mean']:.2f}
                - Std Dev: {stats['std']:.2f}
                - 25th percentile: {stats['25%']:.2f}
                - Median: {stats['50%']:.2f}
                - 75th percentile: {stats['75%']:.2f}
                - Trend: {stats['trend']:.2f} ({stats['percent_change']:.2f}%)
                """
            
            return stats_str
    
    def normalize_data(self, data, method='minmax'):
        """Normalize data by column using the specified method
        
        Args:
            data: DataFrame to normalize
            method: Normalization method ('minmax', 'zscore', or 'robust')
            
        Returns:
            Normalized DataFrame with the same columns
        """
        # Create a copy to avoid modifying the original
        normalized = data.copy()
        
        # Skip timestamp column
        for col in data.columns:
            if col == 'timestamp':
                continue
            
            if method == 'minmax':
                # Min-max normalization: (x - min) / (max - min)
                min_val = data[col].min()
                max_val = data[col].max()
                if max_val > min_val:  # Avoid division by zero
                    normalized[col] = (data[col] - min_val) / (max_val - min_val)
            
            elif method == 'zscore':
                # Z-score normalization: (x - mean) / std
                mean_val = data[col].mean()
                std_val = data[col].std()
                if std_val > 0:  # Avoid division by zero
                    normalized[col] = (data[col] - mean_val) / std_val
            
            elif method == 'robust':
                # Robust normalization: (x - median) / IQR
                median_val = data[col].median()
                q1 = data[col].quantile(0.25)
                q3 = data[col].quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:  # Avoid division by zero
                    normalized[col] = (data[col] - median_val) / iqr
            
            else:
                logger.warning(f"Unknown normalization method: {method}. Using original data for {col}.")
        
        return normalized

    def get_time_window(self, start_time, end_time=None, normalize=False, norm_method='minmax'):
        """Get sensor data for a specific time window with optional normalization
        
        Args:
            start_time: Start time for the window
            end_time: End time for the window (defaults to start_time + 1 hour)
            normalize: Whether to normalize the data
            norm_method: Normalization method ('minmax', 'zscore', or 'robust')
            
        Returns:
            DataFrame with sensor data for the specified time window
        """
        # Convert to datetime if strings
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
        if end_time is None:
            end_time = start_time + timedelta(hours=1)
        elif isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        
        # Filter data for the time window
        window_data = self.sensor_data[
            (self.sensor_data['timestamp'] >= start_time) & 
            (self.sensor_data['timestamp'] < end_time)
        ].copy()
        
        # Apply normalization if requested
        if normalize:
            # Keep timestamp column as is
            timestamp_col = window_data['timestamp'].copy()
            # Normalize the rest
            normalized_data = self.normalize_data(window_data, method=norm_method)
            # Ensure timestamp is preserved exactly
            normalized_data['timestamp'] = timestamp_col
            return normalized_data
        
        return window_data

    async def detect_drift(self, sensor_id, start_time, end_time=None, use_summaries=True, use_data=True, use_stats=False, normalize=False, norm_method='minmax'):
        """Detect drift in a specific sensor using the LLM agent with optional data normalization"""
        # Get data for the time window with optional normalization
        window_data = self.get_time_window(start_time, end_time, normalize=normalize, norm_method=norm_method)
        
        # Format data for the agent - include only timestamp and the sensor column if use_data is True
        sensor_data_str = "None"
        if use_data:
            sensor_data = window_data[['timestamp', sensor_id]]
            sensor_data_str = sensor_data.to_string(index=False)
            if normalize:
                sensor_data_str = f"Normalized data ({norm_method} method):\n{sensor_data_str}"
        
        # Get summary if available and requested
        summary_str = "None"
        if use_summaries:
            summary = self.get_summary_for_window(start_time, end_time)
            if summary:
                summary_str = f"\nExpert summary for this time period:\n{summary}"
        
        # Get statistics if requested
        stats_str = "None"
        if use_stats:
            stats_str = f"\n{self.get_window_statistics(window_data, sensor_id)}"

             # Prepare prompt for the agent
            prompt = f"""
            Analyze the following HVAC sensor data to determine if there is drift in the {sensor_id} sensor.

            Sensor data:
            {sensor_data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of drift in the {sensor_id} sensor? Provide your analysis, including:
            1. Concise, key observations from the sensor data. Include only the current statistics in your observations.
            2. Whether you believe drift is present (yes/no)
            3. Your confidence level (0-100%)
            4. If drift is present, provide a concise explanation for your conclusion
            """ 
        else:
            # Prepare prompt for the agent
            prompt = f"""
            Analyze the following HVAC sensor data to determine if there is drift in the {sensor_id} sensor.

            Sensor data:
            {sensor_data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of drift in the {sensor_id} sensor? Provide your analysis, including:
            1. Concise, key observations from the sensor data
            2. Whether you believe drift is present (yes/no)
            3. Your confidence level (0-100%)
            4. If drift is present, provide a concise explanation for your conclusion
            """
        
        # Get response from agent (now a DriftSchema object)
        response = await self._call_specialized_agent(prompt, DriftSchema)
        logger.info(f"Agent response for drift detection ({sensor_id}):\n{response}")
        
        # Use fields from the schema directly
        has_drift = response.has_drift
        confidence = response.confidence
        key_observation = response.key_observation
        explanation = response.explanation

        # Get ground truth if available
        ground_truth = None
        if self.drift_truth is not None:
                window_truth = self.get_truth_for_window("drift", start_time, end_time, evaluation_only=True)
                if window_truth is not None and not window_truth.empty:
                    drift_truth_col = f"{sensor_id}_has_drift"
                if drift_truth_col in window_truth.columns:
                    ground_truth = bool(window_truth[drift_truth_col].any())
        
        # Update detection history and calibrate confidence if needed
        if ground_truth is not None and self.use_calibration:
            self.update_detection_history("drift", sensor_id, has_drift, confidence, ground_truth)
            confidence = self.calibrate_confidence(confidence, sensor_id, "drift")
        
        return {
            "sensor_id": sensor_id,
            "start_time": start_time,
            "end_time": end_time,
            "has_drift": has_drift,
            "confidence": confidence,
            "ground_truth": ground_truth,
            "key_observation": key_observation,
            "explanation": explanation,
            "full_response": response.model_dump() if hasattr(response, "model_dump") else str(response)
        }
    
    async def detect_fault(self, fault_type, start_time, end_time=None, use_summaries=True, use_data=True, use_stats=False, normalize=False, norm_method='minmax'):
        """Detect a specific type of fault using the LLM agent with optional data normalization"""
        # Get data for the time window with optional normalization
        window_data = self.get_time_window(start_time, end_time, normalize=normalize, norm_method=norm_method)
        
        # Format data for the agent - include all columns if use_data is True
        data_str = "None"
        if use_data:
            data_str = window_data.to_string(index=False)
            if normalize:
                data_str = f"Normalized data ({norm_method} method):\n{data_str}"
        
        # Get summary if available and requested
        summary_str = "None"
        if use_summaries:
            summary = self.get_summary_for_window(start_time, end_time)
            if summary:
                summary_str = f"\nExpert summary for this time period:\n{summary}"
        
        # Get statistics if requested
        stats_str = "None"
        if use_stats:
            stats_str = f"\n{self.get_window_statistics(window_data)}"
            # Prepare prompt for the agent
            prompt = f"""
            Analyze the following HVAC sensor data to determine if there is a {fault_type} fault.        

            Sensor data:
            {data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of a {fault_type}? Provide your analysis, including:
            1. Concise, key observations from the sensor data. Include the statistics in your observations.
            2. Whether you believe a {fault_type} is present (yes/no)
            3. Your confidence level (0-100%)
            4. If {fault_type} is present, provide a concise explanation for your conclusion
            """     
        else:
            # Prepare prompt for the agent
            prompt = f"""
            Analyze the following HVAC sensor data to determine if there is a {fault_type} fault.        

            Sensor data:
            {data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of a {fault_type}? Provide your analysis, including:
            1. Concise, key observations from the sensor data
            2. Whether you believe a {fault_type} is present (yes/no)
            3. Your confidence level (0-100%)
            4. If {fault_type} is present, provide a concise explanation for your conclusion
            """
        
        # Get response from agent (now a FaultSchema object)
        response = await self._call_specialized_agent(prompt, FaultSchema)
        logger.info(f"Agent response for fault detection ({fault_type}):\n{response}")
        
        # Use fields from the schema directly
        has_fault = response.has_fault
        confidence = response.confidence
        key_observation = response.key_observation
        explanation = response.explanation

        # Get ground truth if available
        ground_truth = None
        if self.fault_truth is not None:
            window_truth = self.get_truth_for_window("fault", start_time, end_time, evaluation_only=True)
            if window_truth is not None and not window_truth.empty:
                active_col = f"{fault_type}_active"
                if active_col in window_truth.columns:
                    ground_truth = bool(window_truth[active_col].any())
                elif "has_fault" in window_truth.columns and "fault_type" in window_truth.columns:
                    has_this_fault = window_truth["has_fault"].any() and (window_truth["fault_type"] == fault_type).any()
                    ground_truth = bool(has_this_fault)
        
        # Update detection history and calibrate confidence if needed
        if ground_truth is not None and self.use_calibration:
            self.update_detection_history("fault", fault_type, has_fault, confidence, ground_truth)
            confidence = self.calibrate_confidence(confidence, fault_type, "fault")
        
        return {
            "fault_type": fault_type,
            "start_time": start_time,
            "end_time": end_time,
            "has_fault": has_fault,
            "confidence": confidence,
            "ground_truth": ground_truth,
            "key_observation": key_observation,
            "explanation": explanation,
            "full_response": response.model_dump() if hasattr(response, "model_dump") else str(response)
        }
    
    async def run_monitoring_session(self, start_time=None, end_time=None, window_hours=1, overlap_hours=0, save_results=True, use_data=True, use_stats=False, filename=None, normalize=False, norm_method='minmax'):
        """Run a complete monitoring session with parallel agent calls using classical windowing with optional data normalization"""
        # Load data if not already loaded
        if self.sensor_data is None:
            await self.load_data()
        
        # Get sensor columns (excluding timestamp)
        sensor_columns = [col for col in self.sensor_data.columns if col != 'timestamp']
        
        # Set default start and end times if not provided
        if start_time is None:
            start_time = self.sensor_data['timestamp'].min()
        if end_time is None:
            end_time = self.sensor_data['timestamp'].max()
        
        # Convert to datetime if strings
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
        if isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        
        # Initialize time window
        window_size = timedelta(hours=window_hours)
        step_size = timedelta(hours=window_hours - overlap_hours)
        
        # Calculate the first monitoring point - only start after we have a full window of historical data
        first_monitoring_time = start_time + window_size
        
        # Initialize results
        results = {
            "drift_detections": [],
            "fault_detections": [],
        }
        
        # Process each time window - only start monitoring after we have a full window of historical data
        current_time = first_monitoring_time - window_size  # Start collecting data from the beginning
        monitoring_time = first_monitoring_time  # But only start monitoring at this point
        logger.info(f"Data collection starts at: {current_time}")
        logger.info(f"Monitoring starts at: {monitoring_time}")
        logger.info(f"Monitoring ends at: {end_time}")
        
        while monitoring_time <= end_time:
            window_end = monitoring_time
            logger.info(f"Processing window: {current_time} to {window_end}")
            
            # Record start time for this window
            window_start_time = datetime.now()
            
            # Create tasks for all drift detections (in parallel)
            logger.info(f"Creating {len(sensor_columns)} drift detection tasks")
            drift_tasks = []
            for sensor_id in sensor_columns:
                # Create a wrapper to log when each task starts and finishes
                async def drift_task_wrapper(sensor_id=sensor_id):
                    task_start = datetime.now()
                    logger.info(f"Starting drift detection for {sensor_id}")
                    result = await self.detect_drift(sensor_id, current_time, window_end, 
                                                    use_summaries=self.use_summaries, 
                                                    use_data=use_data,
                                                    use_stats=use_stats,
                                                    normalize=normalize,
                                                    norm_method=norm_method)
                    task_end = datetime.now()
                    logger.info(f"Finished drift detection for {sensor_id} in {(task_end-task_start).total_seconds():.2f}s")
                    return result
                
                drift_tasks.append(drift_task_wrapper())
            
            # Create tasks for all fault detections (in parallel)
            fault_types = ["refrigerant_leak", "compressor_failure", "blocked_filter"]
            logger.info(f"Creating {len(fault_types)} fault detection tasks")
            fault_tasks = []
            for fault_type in fault_types:
                # Create a wrapper to log when each task starts and finishes
                async def fault_task_wrapper(fault_type=fault_type):
                    task_start = datetime.now()
                    logger.info(f"Starting fault detection for {fault_type}")
                    result = await self.detect_fault(fault_type, current_time, window_end, 
                                                   use_summaries=self.use_summaries, 
                                                   use_data=use_data,
                                                   use_stats=use_stats,
                                                   normalize=normalize,
                                                   norm_method=norm_method)
                    task_end = datetime.now()
                    logger.info(f"Finished fault detection for {fault_type} in {(task_end-task_start).total_seconds():.2f}s")
                    return result
                
                fault_tasks.append(fault_task_wrapper())
            
            # Run all tasks concurrently and gather results
            logger.info(f"Running {len(drift_tasks) + len(fault_tasks)} tasks concurrently")
            all_tasks_start = datetime.now()
            
            drift_results = await asyncio.gather(*drift_tasks)
            fault_results = await asyncio.gather(*fault_tasks)
            
            all_tasks_end = datetime.now()
            total_tasks_time = (all_tasks_end - all_tasks_start).total_seconds()
            
            # Calculate the sum of individual task times (approximate)
            total_individual_time = len(drift_tasks) * 2 + len(fault_tasks) * 2  # Assuming 2 seconds per task
            
            # Store results
            results["drift_detections"].extend(drift_results)
            results["fault_detections"].extend(fault_results)
            
            # Log time savings
            window_end_time = datetime.now()
            window_duration = (window_end_time - window_start_time).total_seconds()
            logger.info(f"Window processed in {window_duration:.2f}s")
            logger.info(f"Parallel execution saved approximately {total_individual_time - total_tasks_time:.2f}s")
            
            # Move to next window (with potential overlap)
            current_time += step_size
            monitoring_time += step_size
        
        # Compute performance metrics
        metrics = self.compute_detection_metrics(results)
        results["metrics"] = metrics
        
        # Print calibration summary if enabled
        if self.use_calibration:
            self.print_calibration_summary()
        
        # Print performance metrics
        self.print_detection_metrics(metrics)
        
        # Save results to file if requested
        if save_results:
            self.save_results_to_file(results, filename=filename)
        
        return results

    def compute_detection_metrics(self, results):
        """Compute detection performance metrics with detailed breakdowns"""
        metrics = {}
        
        # Compute drift detection metrics
        drift_detections = results.get("drift_detections", [])
        drift_metrics = self._compute_metrics_for_detections(drift_detections)
        metrics.update(drift_metrics)
        
        # Compute per-sensor drift metrics
        if drift_detections:
            sensor_ids = set(d["sensor_id"] for d in drift_detections)
            drift_by_sensor = {}
            
            for sensor_id in sensor_ids:
                sensor_detections = [d for d in drift_detections if d["sensor_id"] == sensor_id]
                sensor_metrics = self._compute_metrics_for_detections(sensor_detections, prefix=None)
                
                # Extract the core metrics without the prefix
                drift_by_sensor[sensor_id] = {
                    "precision": sensor_metrics.get("precision", 0),
                    "recall": sensor_metrics.get("recall", 0),
                    "f1": sensor_metrics.get("f1", 0),
                    "accuracy": sensor_metrics.get("accuracy", 0),
                    "tp": sensor_metrics.get("tp", 0),
                    "fp": sensor_metrics.get("fp", 0),
                    "tn": sensor_metrics.get("tn", 0),
                    "fn": sensor_metrics.get("fn", 0)
                }
            
            metrics["drift_by_sensor"] = drift_by_sensor
        
        # Compute fault detection metrics
        fault_detections = results.get("fault_detections", [])
        fault_metrics = self._compute_metrics_for_detections(fault_detections, prefix="fault_")
        metrics.update(fault_metrics)
        
        # Compute per-fault type metrics
        if fault_detections:
            fault_types = set(d["fault_type"] for d in fault_detections)
            fault_by_type = {}
            
            for fault_type in fault_types:
                type_detections = [d for d in fault_detections if d["fault_type"] == fault_type]
                type_metrics = self._compute_metrics_for_detections(type_detections, prefix=None)
                
                # Extract the core metrics without the prefix
                fault_by_type[fault_type] = {
                    "precision": type_metrics.get("precision", 0),
                    "recall": type_metrics.get("recall", 0),
                    "f1": type_metrics.get("f1", 0),
                    "accuracy": type_metrics.get("accuracy", 0),
                    "tp": type_metrics.get("tp", 0),
                    "fp": type_metrics.get("fp", 0),
                    "tn": type_metrics.get("tn", 0),
                    "fn": type_metrics.get("fn", 0)
                }
            
            metrics["fault_by_type"] = fault_by_type
        
        # Compute overall metrics
        all_detections = drift_detections + fault_detections
        overall_metrics = self._compute_metrics_for_detections(all_detections, prefix="overall_")
        metrics.update(overall_metrics)
        
        return metrics

    def _compute_metrics_for_detections(self, detections, prefix="drift_"):
        """Helper method to compute metrics for a set of detections"""
        metrics = {}
        
        # Count true positives, false positives, etc.
        tp = fp = tn = fn = 0
        
        for detection in detections:
            # Skip detections without ground truth
            if detection.get("ground_truth") is None:
                breakpoint()
                continue
            
            prediction = detection.get("has_drift", detection.get("has_fault", False))
            ground_truth = detection.get("ground_truth", False)
            
            if prediction and ground_truth:
                tp += 1
            elif prediction and not ground_truth:
                fp += 1
            elif not prediction and ground_truth:
                fn += 1
            else:  # not prediction and not ground_truth
                tn += 1
        
        # Store the raw counts
        if prefix:
            metrics[f"{prefix}tp"] = tp
            metrics[f"{prefix}fp"] = fp
            metrics[f"{prefix}tn"] = tn
            metrics[f"{prefix}fn"] = fn
        else:
            metrics["tp"] = tp
            metrics["fp"] = fp
            metrics["tn"] = tn
            metrics["fn"] = fn
        
        # Compute precision, recall, F1, accuracy
        total = tp + fp + tn + fn
        
        if tp + fp > 0:
            precision = tp / (tp + fp)
        else:
            precision = 0.0
                        
        if tp + fn > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0.0
                        
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        
        if total > 0:
            accuracy = (tp + tn) / total
        else:
            breakpoint()
            accuracy = 0.0
        
        # Store the computed metrics
        if prefix:
            metrics[f"{prefix}precision"] = precision
            metrics[f"{prefix}recall"] = recall
            metrics[f"{prefix}f1"] = f1
            metrics[f"{prefix}accuracy"] = accuracy
        else:
            metrics["precision"] = precision
            metrics["recall"] = recall
            metrics["f1"] = f1
            metrics["accuracy"] = accuracy
        
        return metrics

    def print_detection_metrics(self, metrics, prefix=""):
        """Print detection performance metrics with detailed breakdowns"""
        prefix_str = f"{prefix} " if prefix else ""
        
        logger.info(f"========== {prefix_str}DETECTION PERFORMANCE METRICS ==========")
        
        # Print drift detection metrics
        if "drift_precision" in metrics:
            logger.info(f"{prefix_str}Drift Detection:")
            logger.info(f"  Precision: {metrics['drift_precision']:.4f}")
            logger.info(f"  Recall: {metrics['drift_recall']:.4f}")
            logger.info(f"  F1 Score: {metrics['drift_f1']:.4f}")
            logger.info(f"  Accuracy: {metrics['drift_accuracy']:.4f}")
            
            # Print per-sensor drift metrics if available
            if "drift_by_sensor" in metrics:
                logger.info(f"{prefix_str}Drift Detection by Sensor:")
                for sensor_id, sensor_metrics in metrics["drift_by_sensor"].items():
                    logger.info(f"  {sensor_id}:")
                    logger.info(f"    Precision: {sensor_metrics.get('precision', 0):.4f}")
                    logger.info(f"    Recall: {sensor_metrics.get('recall', 0):.4f}")
                    logger.info(f"    F1 Score: {sensor_metrics.get('f1', 0):.4f}")
                    logger.info(f"    Accuracy: {sensor_metrics.get('accuracy', 0):.4f}")
                    logger.info(f"    True Positives: {sensor_metrics.get('tp', 0)}")
                    logger.info(f"    False Positives: {sensor_metrics.get('fp', 0)}")
                    logger.info(f"    True Negatives: {sensor_metrics.get('tn', 0)}")
                    logger.info(f"    False Negatives: {sensor_metrics.get('fn', 0)}")
        
        # Print fault detection metrics
        if "fault_precision" in metrics:
            logger.info(f"{prefix_str}Fault Detection:")
            logger.info(f"  Precision: {metrics['fault_precision']:.4f}")
            logger.info(f"  Recall: {metrics['fault_recall']:.4f}")
            logger.info(f"  F1 Score: {metrics['fault_f1']:.4f}")
            logger.info(f"  Accuracy: {metrics['fault_accuracy']:.4f}")
            
            # Print per-fault type metrics if available
            if "fault_by_type" in metrics:
                logger.info(f"{prefix_str}Fault Detection by Type:")
                for fault_type, fault_metrics in metrics["fault_by_type"].items():
                    logger.info(f"  {fault_type}:")
                    logger.info(f"    Precision: {fault_metrics.get('precision', 0):.4f}")
                    logger.info(f"    Recall: {fault_metrics.get('recall', 0):.4f}")
                    logger.info(f"    F1 Score: {fault_metrics.get('f1', 0):.4f}")
                    logger.info(f"    Accuracy: {fault_metrics.get('accuracy', 0):.4f}")
                    logger.info(f"    True Positives: {fault_metrics.get('tp', 0)}")
                    logger.info(f"    False Positives: {fault_metrics.get('fp', 0)}")
                    logger.info(f"    True Negatives: {fault_metrics.get('tn', 0)}")
                    logger.info(f"    False Negatives: {fault_metrics.get('fn', 0)}")
        
        # Print overall metrics
        if "overall_precision" in metrics:
            logger.info(f"{prefix_str}Overall Detection:")
            logger.info(f"  Precision: {metrics['overall_precision']:.4f}")
            logger.info(f"  Recall: {metrics['overall_recall']:.4f}")
            logger.info(f"  F1 Score: {metrics['overall_f1']:.4f}")
            logger.info(f"  Accuracy: {metrics['overall_accuracy']:.4f}")
        
        logger.info(f"========== END OF {prefix_str}METRICS SUMMARY ==========")

    def get_truth_for_window(self, detection_type, start_time, end_time, evaluation_only=False):
        """Retrieve ground truth data for a given time window"""
        truth_data = None
        if detection_type == "drift":
            truth_data = self.drift_truth
        elif detection_type == "fault":
            truth_data = self.fault_truth
        else:
            logger.error(f"Invalid detection type requested: {detection_type}")
            return None

        if truth_data is None:
            logger.warning(f"Ground truth data for '{detection_type}' not loaded.")
            return None
        
        # Ensure timestamps are comparable
        start_time_ts = pd.to_datetime(start_time)
        end_time_ts = pd.to_datetime(end_time)
        
        # Filter truth data for the specified time window
        window_truth = truth_data[
            (truth_data['timestamp'] >= start_time_ts) & 
            (truth_data['timestamp'] < end_time_ts)
        ]
        
        # If evaluation_only is True, only return the last hour
        if evaluation_only and not window_truth.empty:
            # Calculate the start of the last hour in the window
            last_hour_start = end_time_ts - timedelta(hours=1)
            # Return only the last hour's data
            return window_truth[window_truth['timestamp'] >= last_hour_start]
        
        return window_truth

    def save_results_to_file(self, results, filename=None):
        """Save results to a JSON file"""
        # Create results directory if it doesn't exist
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        # Use custom filename if provided, otherwise generate one with a timestamp
        if filename:
            filepath = results_dir / f"results_{self.dataset_name}_{filename}.json"
        else:
        # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = results_dir / f"results_{self.dataset_name}_{timestamp}.json"
        
        # Convert timestamps to strings for JSON serialization
        serializable_results = self.prepare_results_for_serialization(results)
        
        # Write to file
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")

    def prepare_results_for_serialization(self, results):
        """Prepare results for JSON serialization by converting timestamps to strings"""
        serializable_results = {
            "drift_detections": [],
            "fault_detections": [],
            "metrics": results.get("metrics", {}),
            "cycles": [],
            "cycle_metrics": []
        }
        
        # Convert timestamps in drift detections
        for detection in results.get("drift_detections", []):
            serializable_detection = detection.copy()
            serializable_detection["start_time"] = str(detection["start_time"])
            serializable_detection["end_time"] = str(detection["end_time"])
            serializable_results["drift_detections"].append(serializable_detection)
        
        # Convert timestamps in fault detections
        for detection in results.get("fault_detections", []):
            serializable_detection = detection.copy()
            serializable_detection["start_time"] = str(detection["start_time"])
            serializable_detection["end_time"] = str(detection["end_time"])
            serializable_results["fault_detections"].append(serializable_detection)
        
        # Convert timestamps in cycles
        for cycle in results.get("cycles", []):
            serializable_cycle = cycle.copy()
            if "start_time" in cycle and not isinstance(cycle["start_time"], str):
                serializable_cycle["start_time"] = str(cycle["start_time"])
            if "end_time" in cycle and not isinstance(cycle["end_time"], str):
                serializable_cycle["end_time"] = str(cycle["end_time"])
            serializable_results["cycles"].append(serializable_cycle)
        
        # Add cycle metrics (these typically don't have timestamps to convert)
        serializable_results["cycle_metrics"] = results.get("cycle_metrics", [])
        
        return serializable_results

    async def run_continuous_monitoring(self, start_time=None, end_time=None, cycle_hours=24.0, 
                                       window_hours=1.0, overlap_hours=0.0, save_results=True, 
                                       use_data=True, use_stats=False, filename=None, 
                                       max_history_items=10, generate_plots=True, 
                                       include_historical_data=False, normalize=False, norm_method='minmax',
                                       use_full_historical_data=True, include_historical_stats=False):
        """Run continuous monitoring with learning over time and optional data normalization"""
        # Load data if not already loaded
        if self.sensor_data is None:
            await self.load_data()
        
        # Get sensor columns (excluding timestamp)
        sensor_columns = [col for col in self.sensor_data.columns if col != 'timestamp']
        
        # Set default start and end times if not provided
        if start_time is None:
            start_time = self.sensor_data['timestamp'].min()
        if end_time is None:
            end_time = self.sensor_data['timestamp'].max()
        
        # Convert to datetime if strings
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
        if isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        
        # Initialize results structure with per-cycle metrics
        all_results = {
            "drift_detections": [],
            "fault_detections": [],
            "cycles": [],
            "metrics": {},
            "cycle_metrics": []  # Store metrics for each cycle
        }
        
        # Initialize learning history
        learning_history = {
            "drift": {sensor_id: [] for sensor_id in sensor_columns},
            "fault": {fault_type: [] for fault_type in ["refrigerant_leak", "compressor_failure", "blocked_filter"]}
        }
        
        # Initialize historical data storage if needed
        historical_data = {
            "drift": {sensor_id: {} for sensor_id in sensor_columns},
            "fault": {fault_type: {} for fault_type in ["refrigerant_leak", "compressor_failure", "blocked_filter"]}
        } if include_historical_data else None
        
        # Initialize time window for cycles
        cycle_size = timedelta(hours=cycle_hours)
        current_cycle_start = start_time
        cycle_number = 1
        
        logger.info(f"Starting continuous monitoring from {start_time} to {end_time}")
        logger.info(f"Using cycle duration of {cycle_hours} hours")
        
        # Process data in cycles
        while current_cycle_start < end_time:
            cycle_end = min(current_cycle_start + cycle_size, end_time)
            
            logger.info(f"Starting monitoring cycle {cycle_number}: {current_cycle_start} to {cycle_end}")
            
            # Initialize time window for analysis within this cycle
            window_size = timedelta(hours=window_hours)
            step_size = timedelta(hours=max(0.1, window_hours - overlap_hours))  # Ensure step size is at least 0.1 hours
            
            # Initialize cycle results
            cycle_results = {
                "drift_detections": [],
                "fault_detections": [],
                "start_time": current_cycle_start,
                "end_time": cycle_end,
                "cycle_number": cycle_number
            }
            
            # Calculate the first window start time
            window_start = current_cycle_start
            
            # Process each window in this cycle
            while window_start + window_size <= cycle_end:
                window_end = window_start + window_size
                
                logger.info(f"Processing window: {window_start} to {window_end}")
                process_start_time = datetime.now()
                
                # Get data for this window
                window_data = self.get_time_window(window_start, window_end, normalize=normalize, norm_method=norm_method)
                
                # Create tasks for drift detection
                drift_tasks = []
                for sensor_id in sensor_columns:
                    # Get sensor-specific learning history
                    sensor_history = learning_history["drift"].get(sensor_id, [])
                    
                    # Create task
                    task = self.detect_drift_with_history(
                        sensor_id, window_start, window_end,
                        use_summaries=self.use_summaries,
                        use_data=use_data,
                        use_stats=use_stats,
                        learning_history=sensor_history,
                        historical_data=historical_data["drift"][sensor_id] if include_historical_data else None,
                        normalize=normalize,
                        norm_method=norm_method,
                        use_full_historical_data=use_full_historical_data,
                        include_historical_stats=include_historical_stats
                    )
                    drift_tasks.append(task)
                
                # Create tasks for fault detection
                fault_types = ["refrigerant_leak", "compressor_failure", "blocked_filter"]
                logger.info(f"Creating {len(fault_types)} fault detection tasks")
                fault_tasks = []
                for fault_type in fault_types:
                    # Get fault-specific learning history
                    fault_history = learning_history["fault"].get(fault_type, [])
                    
                    # Create task
                    task = self.detect_fault_with_history(
                        fault_type, window_start, window_end,
                        use_summaries=self.use_summaries,
                        use_data=use_data,
                        use_stats=use_stats,
                        learning_history=fault_history,
                        historical_data=historical_data["fault"][fault_type] if include_historical_data else None,
                        normalize=normalize,
                        norm_method=norm_method,
                        use_full_historical_data=use_full_historical_data,
                        include_historical_stats=include_historical_stats
                    )
                    fault_tasks.append(task)
                
                # Run all tasks in parallel
                all_tasks = drift_tasks + fault_tasks
                results_list = await asyncio.gather(*all_tasks)
                
                # Split results back into drift and fault detections
                drift_results = results_list[:len(drift_tasks)]
                fault_results = results_list[len(drift_tasks):]
                
                # Add results to cycle results
                cycle_results["drift_detections"].extend(drift_results)
                cycle_results["fault_detections"].extend(fault_results)
                
                # Move to next window
                window_start += step_size
                
                # Log time for this window
                process_end_time = datetime.now()
                window_duration = (process_end_time - process_start_time).total_seconds()
                logger.info(f"Window processed in {window_duration:.2f}s")
            
            # Add cycle results to overall results
            all_results["drift_detections"].extend(cycle_results["drift_detections"])
            all_results["fault_detections"].extend(cycle_results["fault_detections"])
            # Compute metrics for this cycle
            cycle_metrics = self.compute_detection_metrics({
                "drift_detections": cycle_results["drift_detections"],
                "fault_detections": cycle_results["fault_detections"]
            })
            
            # Compute cumulative metrics up to this cycle
            cumulative_metrics = self.compute_detection_metrics({
                "drift_detections": all_results["drift_detections"],
                "fault_detections": all_results["fault_detections"]
            })
            

            # Store cycle information with metrics
            cycle_info = {
                "cycle_number": cycle_number,
                "start_time": str(current_cycle_start),
                "end_time": str(cycle_end),
                "drift_count": len(cycle_results["drift_detections"]),
                "fault_count": len(cycle_results["fault_detections"]),
                "metrics": cycle_metrics,
                "cumulative_metrics": cumulative_metrics
            }
            
            all_results["cycles"].append(cycle_info)
            all_results["cycle_metrics"].append({
                "cycle_number": cycle_number,
                "metrics": cycle_metrics,
                "cumulative_metrics": cumulative_metrics
            })
            
            # Print metrics for this cycle
            logger.info(f"===== METRICS FOR CYCLE {cycle_number} =====")
            self.print_detection_metrics(cycle_metrics, prefix="CYCLE")
            logger.info(f"===== CUMULATIVE METRICS THROUGH CYCLE {cycle_number} =====")
            self.print_detection_metrics(cumulative_metrics, prefix="CUMULATIVE")
            
            # Update learning history if enabled
            if include_historical_data or include_historical_stats:
                # Process drift detections
                for detection in cycle_results["drift_detections"]:
                    sensor_id = detection["sensor_id"]
                    
                    # Only add items with ground truth for learning
                    if detection["ground_truth"] is not None:
                        time_period = f"{detection['start_time']} to {detection['end_time']}"
                        
                        # Create learning item
                        learning_item = {
                            "time_period": time_period,
                            "has_drift": detection["ground_truth"],
                            "prediction": detection["has_drift"],
                            "was_correct": detection["has_drift"] == detection["ground_truth"],
                            "key_observation": detection["key_observation"],
                            "explanation": detection["explanation"]
                        }
                        
                        # Store raw data if enabled
                        if include_historical_data:
                            window_data = self.get_time_window(detection['start_time'], detection['end_time'], normalize=normalize, norm_method=norm_method)
                            if not window_data.empty:
                                sensor_data = window_data[['timestamp', sensor_id]]
                                historical_data["drift"][sensor_id][time_period] = sensor_data
                        
                        # Add to history, keeping only the most recent items
                        learning_history["drift"][sensor_id].append(learning_item)
                        if len(learning_history["drift"][sensor_id]) > max_history_items:
                            oldest_item = learning_history["drift"][sensor_id].pop(0)
                            # Also remove corresponding historical data if it exists
                            if include_historical_data and oldest_item["time_period"] in historical_data["drift"][sensor_id]:
                                del historical_data["drift"][sensor_id][oldest_item["time_period"]]
                
                # Process fault detections (similar logic)
                for detection in cycle_results["fault_detections"]:
                    fault_type = detection["fault_type"]
                    
                    # Only add items with ground truth for learning
                    if detection["ground_truth"] is not None:
                        time_period = f"{detection['start_time']} to {detection['end_time']}"
                        
                        # Create learning item
                        learning_item = {
                            "time_period": time_period,
                            "has_fault": detection["ground_truth"],
                            "prediction": detection["has_fault"],
                            "was_correct": detection["has_fault"] == detection["ground_truth"],
                            "key_observation": detection["key_observation"],
                            "explanation": detection["explanation"]
                        }
                        
                        # Store raw data if enabled
                        if include_historical_data:
                            window_data = self.get_time_window(detection['start_time'], detection['end_time'], normalize=normalize, norm_method=norm_method)
                            if not window_data.empty:
                                historical_data["fault"][fault_type][time_period] = window_data
                        
                        # Add to history, keeping only the most recent items
                        learning_history["fault"][fault_type].append(learning_item)
                        if len(learning_history["fault"][fault_type]) > max_history_items:
                            oldest_item = learning_history["fault"][fault_type].pop(0)
                            # Also remove corresponding historical data if it exists
                            if include_historical_data and oldest_item["time_period"] in historical_data["fault"][fault_type]:
                                del historical_data["fault"][fault_type][oldest_item["time_period"]]
            
            # Move to next cycle
            current_cycle_start = cycle_end
            cycle_number += 1
            
            # Log learning history stats
            if include_historical_data:
                logger.info("Current learning history stats:")
                for sensor_id, history in learning_history["drift"].items():
                    logger.info(f"  Drift - {sensor_id}: {len(history)} examples")
                for fault_type, history in learning_history["fault"].items():
                    logger.info(f"  Fault - {fault_type}: {len(history)} examples")
        
        # Compute final overall performance metrics
        all_results["metrics"] = self.compute_detection_metrics(all_results)
        
        # Print final performance metrics
        logger.info("========== FINAL DETECTION PERFORMANCE METRICS ==========")
        self.print_detection_metrics(all_results["metrics"])
        
        # Save final results to file if requested
        if save_results:
            self.save_results_to_file(all_results, filename=filename)
        
        # Generate plots if requested
        if generate_plots and save_results:
            self.generate_performance_plots(all_results, filename)
        
        return all_results

    async def detect_drift_with_history(self, sensor_id, start_time, end_time=None, 
                                       use_summaries=True, use_data=True, use_stats=False,
                                       learning_history=None, historical_data=None,
                                       normalize=False, norm_method='minmax',
                                       use_full_historical_data=True, include_historical_stats=False):
        """Detect drift in a specific sensor using the LLM agent with learning history and optional data normalization"""
        # Get data for the time window with optional normalization
        window_data = self.get_time_window(start_time, end_time, normalize=normalize, norm_method=norm_method)
        
        # Format data for the agent - include only timestamp and the sensor column if use_data is True
        sensor_data_str = "None"
        if use_data:
            sensor_data = window_data[['timestamp', sensor_id]]
            sensor_data_str = sensor_data.to_string(index=False)
            if normalize:
                sensor_data_str = f"Normalized data ({norm_method} method):\n{sensor_data_str}"
        
        # Get summary if available and requested
        summary_str = "None"
        if use_summaries:
            summary = self.get_summary_for_window(start_time, end_time)
            if summary:
                summary_str = f"\nExpert summary for this time period:\n{summary}"
        
        # Get statistics if requested
        stats_str = "None"
        if use_stats:
            stats_str = f"\n{self.get_window_statistics(window_data, sensor_id)}"
        
        # Add learning history if available
        history_str = ""
        if (learning_history and len(learning_history) > 0) or include_historical_stats:
            # Consolidate overlapping windows by their end timestamps
            consolidated_history = {}
            for item in learning_history:
                # Extract end timestamp from the time period string
                # Assuming format "start_time to end_time"
                try:
                    end_time_str = item['time_period'].split(" to ")[1]
                    # Store only the most recent prediction for each end timestamp
                    consolidated_history[end_time_str] = {
                        'has_drift': item['has_drift'],
                        'key_observation': item['key_observation'],
                        'was_correct': item['was_correct'],
                        'explanation': item['explanation'],
                        'time_period': item['time_period']
                    }
                except (IndexError, AttributeError):
                    # Handle malformed time_period strings
                    continue
            
            # Format the consolidated history
            history_str = "\nBased on previous analysis, use these examples to improve your predictions:\n"
            # Sort by end time - no need to limit since it's already managed upstream
            sorted_items = sorted(consolidated_history.items())
            
            # Consolidate historical data to avoid overlaps
            consolidated_historical_data = {}
            if historical_data:
                for end_time_str, item in sorted_items:
                    if item['time_period'] in historical_data:
                        history_data = historical_data[item['time_period']]
                        if not history_data.empty:
                            if use_full_historical_data:
                                # Use full historical data
                                consolidated_historical_data[item['time_period']] = history_data
                            else:
                                # Use only the last element
                                consolidated_historical_data[item['time_period']] = history_data.tail(1)

            for i, (end_time_str, item) in enumerate(sorted_items):
                history_str += f"Example {i+1}: Time period {item['time_period']}\n"
                history_str += f"- Actual drift present: {item['has_drift']}\n"
                history_str += f"- Key observation: {item['key_observation']}\n"
                
                # Add historical raw data if available (now consolidated)
                if item['time_period'] in consolidated_historical_data:
                    if use_full_historical_data:
                        history_str += f"- Historical data for this period:\n"
                    else:
                        history_str += f"- Final data for this period:\n"
                    history_data = consolidated_historical_data[item['time_period']]
                    history_str += history_data.to_string(index=False) + "\n\n"
                
                if item['was_correct']:
                    history_str += f"- Correct analysis: {item['explanation']}\n"
                else:
                    history_str += f"- Incorrect analysis: {item['explanation']}\n"
                    history_str += f"  This analysis was wrong.\n"
                history_str += "\n"

        if use_stats:
            prompt = f"""
            {history_str}

            Analyze the following HVAC sensor data to determine if there is drift in the {sensor_id} sensor.

            Sensor data:
            {sensor_data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of drift in the {sensor_id} sensor? Provide your analysis, including:
            1. Concise, key observations from the sensor data. Include the statistics in your observations.
            2. Whether you believe drift is present (yes/no)
            3. Your confidence level (0-100%)
            4. If drift is present, provide a concise explanation for your conclusion
            """
        else:
            prompt = f"""
            {history_str}

            Analyze the following HVAC sensor data to determine if there is drift in the {sensor_id} sensor.

            Sensor data:
            {sensor_data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of drift in the {sensor_id} sensor? Provide your analysis, including:
            1. Concise, key observations from the sensor data
            2. Whether you believe drift is present (yes/no)
            3. Your confidence level (0-100%)
            4. If drift is present, provide a concise explanation for your conclusion
            """
            
        # Call the specialized agent
        response = await self._call_specialized_agent(prompt, DriftSchema)
        
        # Extract response fields
        key_observation = response.key_observation
        has_drift = response.has_drift
        confidence = response.confidence / 100.0  # Convert percentage to decimal
        explanation = response.explanation
        # Get ground truth if available
        ground_truth = None
        if self.drift_truth is not None:
            window_truth = self.get_truth_for_window("drift", start_time, end_time, evaluation_only=True)
            if window_truth is not None and not window_truth.empty:
                drift_truth_col = f"{sensor_id}_has_drift"
                if drift_truth_col in window_truth.columns:
                    ground_truth = bool(window_truth[drift_truth_col].any())
        
        # Apply confidence calibration if enabled
        if self.use_calibration and ground_truth is not None:
            self.update_detection_history("drift", sensor_id, has_drift, ground_truth, confidence)
            confidence = self.calibrate_confidence(confidence, sensor_id, "drift")
        
        # Return the result
        return {
            "sensor_id": sensor_id,
            "start_time": start_time,
            "end_time": end_time,
            "has_drift": has_drift,
            "confidence": confidence,
            "ground_truth": ground_truth,
            "key_observation": key_observation,
            "explanation": explanation,
            "analysis": response.model_dump() if hasattr(response, "model_dump") else str(response)
        }

    async def detect_fault_with_history(self, fault_type, start_time, end_time=None, 
                                       use_summaries=True, use_data=True, use_stats=False,
                                       learning_history=None, historical_data=None,
                                       normalize=False, norm_method='minmax',
                                       use_full_historical_data=True, include_historical_stats=False):
        """Detect a specific type of fault using the LLM agent with learning history and optional data normalization"""
        # Get data for the time window with optional normalization
        window_data = self.get_time_window(start_time, end_time, normalize=normalize, norm_method=norm_method)
        
        # Format data for the agent
        data_str = "None"
        if use_data:
            data_str = window_data.to_string(index=False)
            if normalize:
                data_str = f"Normalized data ({norm_method} method):\n{data_str}"
        
        # Get summary if available and requested
        summary_str = "None"
        if use_summaries:
            summary = self.get_summary_for_window(start_time, end_time)
            if summary:
                summary_str = f"\nExpert summary for this time period:\n{summary}"
        
        # Get statistics if requested
        stats_str = "None"
        if use_stats:
            stats_str = f"\n{self.get_window_statistics(window_data)}"
        
        # Add learning history if available
        history_str = ""
        if (learning_history and len(learning_history) > 0) or include_historical_stats:
            # Consolidate overlapping windows by their end timestamps
            consolidated_history = {}
            for item in learning_history:
                # Extract end timestamp from the time period string
                # Assuming format "start_time to end_time"
                try:
                    end_time_str = item['time_period'].split(" to ")[1]
                    # Store only the most recent prediction for each end timestamp
                    consolidated_history[end_time_str] = {
                        'has_fault': item['has_fault'],
                        'key_observation': item['key_observation'],
                        'was_correct': item['was_correct'],
                        'explanation': item['explanation'],
                        'time_period': item['time_period']
                    }
                except (IndexError, AttributeError):
                    # Handle malformed time_period strings
                    continue
            
            # Format the consolidated history
            history_str = "\nBased on previous analysis, use these examples to improve your predictions:\n"
            # Sort by end time - no need to limit since it's already managed upstream
            sorted_items = sorted(consolidated_history.items())

            # Consolidate historical data to avoid overlaps
            consolidated_historical_data = {}
            if historical_data:
                for end_time_str, item in sorted_items:
                    if item['time_period'] in historical_data:
                        history_data = historical_data[item['time_period']]
                        if not history_data.empty:
                            if use_full_historical_data:
                                # Use full historical data
                                consolidated_historical_data[item['time_period']] = history_data
                            else:
                                # Use only the last element
                                consolidated_historical_data[item['time_period']] = history_data.tail(1)

            for i, (end_time_str, item) in enumerate(sorted_items):
                history_str += f"Example {i+1}: Time period {item['time_period']}\n"
                history_str += f"- Actual fault present: {item['has_fault']}\n"
                history_str += f"- Key observation: {item['key_observation']}\n"
                
                # Add historical raw data if available (now consolidated)
                if item['time_period'] in consolidated_historical_data:
                    if use_full_historical_data:
                        history_str += f"- Historical data for this period:\n"
                    else:
                        history_str += f"- Final data for this period:\n"
                    history_data = consolidated_historical_data[item['time_period']]
                    history_str += history_data.to_string(index=False) + "\n\n"
                
                if item['was_correct']:
                    history_str += f"- Correct analysis: {item['explanation']}\n"
                else:
                    history_str += f"- Incorrect analysis: {item['explanation']}\n"
                    history_str += f"  This analysis was wrong.\n"
                history_str += "\n"
        
        if use_stats:
            # Prepare prompt for the agent
            prompt = f"""
            {history_str}

            Analyze the following HVAC sensor data to determine if there is a {fault_type} fault.
            
            Sensor data:
            {data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of a {fault_type} fault? Provide your analysis, including:
            1. Concise, key observations from the sensor data. Include only the current statistics in your observations.
            2. Whether you believe a {fault_type} fault is present (yes/no)
            3. Your confidence level (0-100%)
            4. If a fault is present, provide a concise explanation for your conclusion
            """
        else:
            # Prepare prompt for the agent
            prompt = f"""
            {history_str}

            Analyze the following HVAC sensor data to determine if there is a {fault_type} fault.
            
            Sensor data:
            {data_str}

            Statistics:
            {stats_str}

            Summary:
            {summary_str}
            
            Is there evidence of a {fault_type} fault? Provide your analysis, including:
            1. Concise, key observations from the sensor data
            2. Whether you believe a {fault_type} fault is present (yes/no)
            3. Your confidence level (0-100%)
            4. If a fault is present, provide a concise explanation for your conclusion
            """

        # Call the specialized agent
        response = await self._call_specialized_agent(prompt, FaultSchema)
        
        # Extract response fields
        key_observation = response.key_observation
        has_fault = response.has_fault
        confidence = response.confidence / 100.0  # Convert percentage to decimal
        explanation = response.explanation
        
        # Get ground truth if available
        ground_truth = None
        if self.fault_truth is not None:
            window_truth = self.get_truth_for_window("fault", start_time, end_time, evaluation_only=True)
            if window_truth is not None and not window_truth.empty:
                active_col = f"{fault_type}_active"
                if active_col in window_truth.columns:
                    ground_truth = bool(window_truth[active_col].any())
        
        # Apply confidence calibration if enabled
        if self.use_calibration and ground_truth is not None:
            self.update_detection_history("fault", fault_type, has_fault, ground_truth, confidence)
            confidence = self.calibrate_confidence(confidence, fault_type, "fault")
        
        return {
            "fault_type": fault_type,
            "start_time": start_time,
            "end_time": end_time,
            "has_fault": has_fault,
            "confidence": confidence,
            "ground_truth": ground_truth,
            "key_observation": key_observation,
            "explanation": explanation,
            "analysis": response.model_dump() if hasattr(response, "model_dump") else str(response)
        }

    def generate_performance_plots(self, results, filename=None):
        """Generate plots of performance metrics over cycles"""
        # Extract cycle metrics
        cycles = [m["cycle_number"] for m in results["cycle_metrics"]]
        
        # Create directory for plots
        plots_dir = os.path.join("results", "plots")
        os.makedirs(plots_dir, exist_ok=True)
        base_filename = filename or f"results_{self.dataset_name}"
        
        # Only generate per-entity plots
        self._plot_per_sensor_metrics(cycles, results, plots_dir, base_filename)
        self._plot_per_fault_metrics(cycles, results, plots_dir, base_filename)
        self._plot_per_cycle_metrics(cycles, results, plots_dir, base_filename)
        
        logger.info(f"Performance plots saved to {plots_dir}")

    def _plot_per_cycle_metrics(self, cycles, results, plots_dir, base_filename):
        """Plot per-cycle performance metrics (non-cumulative)"""
        
        # Plot per-cycle sensor-specific metrics
        self._plot_per_entity_per_cycle_metrics(
            cycles=cycles,
            results=results,
            entity_type='drift',
            title_base='Per-Cycle Drift Detection',
            filepath_base='per_cycle_drift_by_sensor',
            plots_dir=plots_dir,
            base_filename=base_filename
        )
        
        # Plot per-cycle fault-specific metrics
        self._plot_per_entity_per_cycle_metrics(
            cycles=cycles,
            results=results,
            entity_type='fault',
            title_base='Per-Cycle Fault Detection',
            filepath_base='per_cycle_fault_by_type',
            plots_dir=plots_dir,
            base_filename=base_filename
        )

    def _plot_per_entity_per_cycle_metrics(self, cycles, results, entity_type, title_base, filepath_base, plots_dir, base_filename):
        """Plot per-cycle metrics for each entity (sensor or fault type) in separate subplots without dual axes"""
        # Get all unique entities
        all_entities = set()
        metrics_key = f"{entity_type}_by_{'sensor' if entity_type == 'drift' else 'type'}"
        entity_label = 'Sensor' if entity_type == 'drift' else 'Fault Type'
        
        for cycle_metrics in results["cycle_metrics"]:
            if metrics_key in cycle_metrics["metrics"]:
                all_entities.update(cycle_metrics["metrics"][metrics_key].keys())
        
        all_entities = sorted(list(all_entities))
        num_entities = len(all_entities)
        
        if num_entities == 0:
            logger.warning(f"No {entity_label.lower()}s found for per-cycle metrics plotting")
            return
        
        # Create figure with grid of subplots - each entity gets a row with two plots (F1 and Accuracy)
        fig, axes = plt.subplots(num_entities, 2, figsize=(14, 4*num_entities))
        fig.suptitle(f'{title_base} Metrics by {entity_label}', fontsize=16)
        
        # Handle case of a single entity (axes won't be a 2D array)
        if num_entities == 1:
            axes = axes.reshape(1, 2)
        
        # Plot metrics for each entity in its own row of subplots
        for i, entity_id in enumerate(all_entities):
            # Get F1 and accuracy values for this entity
            f1_values = []
            acc_values = []
            for cycle_metrics in results["cycle_metrics"]:
                metrics = cycle_metrics["metrics"]
                if metrics_key in metrics and entity_id in metrics[metrics_key]:
                    f1_values.append(metrics[metrics_key][entity_id].get("f1", 0))
                    acc_values.append(metrics[metrics_key][entity_id].get("accuracy", 0))
                else:
                    f1_values.append(0)
                    acc_values.append(0)
            
            # Plot F1 score in the first column
            axes[i, 0].plot(cycles, f1_values, 'b-o')
            axes[i, 0].set_ylabel('F1 Score')
            axes[i, 0].set_title(f'{entity_id} - F1 Score')
            axes[i, 0].set_xlabel('Cycle')
            axes[i, 0].grid(True, alpha=0.3)
            
            # Plot accuracy in the second column
            axes[i, 1].plot(cycles, acc_values, 'r-s')
            axes[i, 1].set_ylabel('Accuracy')
            axes[i, 1].set_title(f'{entity_id} - Accuracy')
            axes[i, 1].set_xlabel('Cycle')
            axes[i, 1].grid(True, alpha=0.3)
        
        # Adjust layout and save
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # Make room for suptitle
        plt.savefig(os.path.join(plots_dir, f"{base_filename}_{filepath_base}_metrics.png"))
        plt.close()

    def _plot_per_sensor_metrics(self, cycles, results, plots_dir, base_filename):
        """Plot per-sensor drift metrics in a combined figure"""
        self._plot_per_entity_metrics_combined(
            cycles=cycles,
            results=results,
            entity_type='drift',
            title_base='Drift Detection',
            filepath_base='drift_by_sensor',
            plots_dir=plots_dir,
            base_filename=base_filename
        )

    def _plot_per_fault_metrics(self, cycles, results, plots_dir, base_filename):
        """Plot per-fault type metrics in a combined figure"""
        self._plot_per_entity_metrics_combined(
            cycles=cycles,
            results=results,
            entity_type='fault',
            title_base='Fault Detection',
            filepath_base='fault_by_type',
            plots_dir=plots_dir,
            base_filename=base_filename
        )

    def _plot_per_entity_metrics_combined(self, cycles, results, entity_type, title_base, filepath_base, plots_dir, base_filename):
        """Plot F1 and accuracy metrics for entities in a single figure with subplots arranged vertically"""
        plt.figure(figsize=(16, 12))  # Taller figure for vertical arrangement
        
        # Get all unique entities
        all_entities = set()
        metrics_key = f"{entity_type}_by_{'sensor' if entity_type == 'drift' else 'type'}"
        entity_label = 'Sensor' if entity_type == 'drift' else 'Fault Type'
        
        for cycle_metrics in results["cycle_metrics"]:
            if metrics_key in cycle_metrics["cumulative_metrics"]:
                all_entities.update(cycle_metrics["cumulative_metrics"][metrics_key].keys())
        
        # Create subplots - top subplot for F1 score
        plt.subplot(2, 1, 1)  # 2 rows, 1 column, first plot (top)
        
        # Plot F1 score for each entity
        for entity_id in all_entities:
            f1_values = []
            for cycle_metrics in results["cycle_metrics"]:
                metrics = cycle_metrics["cumulative_metrics"]
                if metrics_key in metrics and entity_id in metrics[metrics_key]:
                    f1_values.append(metrics[metrics_key][entity_id].get("f1", 0))
                else:
                    f1_values.append(0)
            
            plt.plot(cycles, f1_values, label=entity_id)
        
        plt.title(f'{title_base} F1 Score by {entity_label}')
        plt.xlabel('Cycle')
        plt.ylabel('F1 Score')
        plt.legend()
        plt.grid(True)
        
        # Bottom subplot for accuracy
        plt.subplot(2, 1, 2)  # 2 rows, 1 column, second plot (bottom)
        
        # Plot accuracy for each entity
        for entity_id in all_entities:
            accuracy_values = []
            for cycle_metrics in results["cycle_metrics"]:
                metrics = cycle_metrics["cumulative_metrics"]
                if metrics_key in metrics and entity_id in metrics[metrics_key]:
                    accuracy_values.append(metrics[metrics_key][entity_id].get("accuracy", 0))
                else:
                    accuracy_values.append(0)
            
            plt.plot(cycles, accuracy_values, label=entity_id)
        
        plt.title(f'{title_base} Accuracy by {entity_label}')
        plt.xlabel('Cycle')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"{base_filename}_{filepath_base}_metrics.png"))
        plt.close()


# Example usage
if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run HVAC monitoring with a single agent')
    parser.add_argument('--dataset', type=str, default="complex_short", help='Dataset name')
    parser.add_argument('--start_time', type=str, help='Start time (YYYY-MM-DD HH:MM:SS)')
    parser.add_argument('--end_time', type=str, help='End time (YYYY-MM-DD HH:MM:SS)')
    parser.add_argument('--window', type=float, default=24.0, help='Window size in hours')
    parser.add_argument('--overlap', type=float, default=23.0, help='Window overlap in hours')
    parser.add_argument('--use_summaries', action='store_true', help='Use expert summaries in analysis')
    parser.add_argument('--no_summaries', dest='use_summaries', action='store_false', help='Do not use expert summaries')
    parser.add_argument('--use_calibration', action='store_true', help='Use confidence calibration')
    parser.add_argument('--no_calibration', dest='use_calibration', action='store_false', help='Do not use confidence calibration')
    parser.add_argument('--use_data', action='store_true', help='Include raw sensor data in analysis')
    parser.add_argument('--no_data', dest='use_data', action='store_false', help='Do not include raw sensor data')
    parser.add_argument('--use_stats', action='store_true', help='Include statistical summaries of sensor data.')
    parser.add_argument('--no_stats', dest='use_stats', action='store_false', help='Do not include statistical summaries')
    parser.add_argument('--filename', type=str, help='Custom filename for the results JSON file')
    parser.add_argument('--continuous', action='store_true', help='Run in continuous monitoring mode with learning')
    parser.add_argument('--cycle_hours', type=float, default=24.0, help='Hours between evaluations in continuous mode')
    parser.add_argument('--max_history', type=int, default=24.0, help='Maximum number of historical items for learning')
    parser.add_argument('--plot', action='store_true', help='Generate performance plots')
    parser.add_argument('--model', type=str, default="gpt-4.1-nano", help='Model to use for analysis (e.g., gpt-4.1-nano, gpt-4o)')
    parser.add_argument('--include_historical_data', action='store_true', 
                        help='Include raw data in learning history')
    parser.add_argument('--use_full_historical_data', action='store_true')
    parser.add_argument('--include_historical_stats', action='store_true', help='Include statistical summaries of sensor data in learning history')
    parser.add_argument('--normalize', action='store_true', help='Normalize sensor data')
    parser.add_argument('--norm_method', type=str, default='minmax', choices=['minmax', 'zscore', 'robust'], 
                        help='Normalization method (minmax, zscore, or robust)')
    
    # Set defaults
    parser.set_defaults(use_summaries=False, use_calibration=False, use_data=True, use_stats=False, 
                        continuous=False, plot=True, include_historical_data=False, normalize=False)
    args = parser.parse_args()

    # Require API key via environment variable
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "Missing OPENAI_API_KEY. Set it in your environment, e.g.:\n"
            "  export OPENAI_API_KEY='...'\n"
            "and rerun."
        )
    
    # Create monitor
    monitor = MultiAgentHVACMonitor(
        dataset_name=args.dataset,
        use_summaries=args.use_summaries,
        use_calibration=args.use_calibration,
        model=args.model
    )
    
    # Run monitoring session with normalization options
    if args.continuous:
        results = asyncio.run(monitor.run_continuous_monitoring(
            start_time=args.start_time,
            end_time=args.end_time,
            cycle_hours=args.cycle_hours,
            window_hours=args.window,
            overlap_hours=args.overlap,
            use_data=args.use_data,
            use_stats=args.use_stats,
            filename=args.filename,
            max_history_items=args.max_history,
            generate_plots=args.plot,
            include_historical_data=args.include_historical_data,
            normalize=args.normalize,
            norm_method=args.norm_method,
            use_full_historical_data=args.use_full_historical_data,
            include_historical_stats=args.include_historical_stats
        ))
    else:
        results = asyncio.run(monitor.run_monitoring_session(
            start_time=args.start_time,
            end_time=args.end_time,
            window_hours=args.window,
            overlap_hours=args.overlap,
            use_data=args.use_data,
            use_stats=args.use_stats,
            filename=args.filename,
            normalize=args.normalize,
            norm_method=args.norm_method
        )) 