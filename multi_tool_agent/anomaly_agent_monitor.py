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

class AnomalySchema(BaseModel):
    key_observation: str
    has_anomaly: bool
    explanation: str

class FaultClassificationSchema(BaseModel):
    refrigerant_leak: bool
    compressor_failure: bool
    blocked_filter: bool
    explanation: str

class SingleFaultClassificationSchema(BaseModel):
    has_fault: bool
    explanation: str

class AnomalyAgentMonitor(HVACMonitoringBase):
    """Agent-based system that monitors HVAC sensors for anomalies"""
    
    def __init__(self, data_dir="data/datasets", dataset_name="complex_short", model="gpt-4.1-nano"):
        """Initialize the monitoring system
        
        Args:
            data_dir: Directory containing dataset files
            dataset_name: Name of the dataset to use
            model: Model to use for analysis
        """
        super().__init__(data_dir, dataset_name)
        self.model = model
        logger.info(f"Initialized anomaly agent monitor with model: {self.model}")
        self.openai_client = openai.OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
        self.normal_data = None
        self.normal_stats = None
        self.history = []
        self.current_history_window = []
        self.cycle_metrics = []
    
    def _get_anomaly_detection_instruction(self):
        """Get the system instruction for the agent"""
        return """
        You are an expert HVAC monitoring system. Your job is to analyze sensor data from HVAC systems
        to detect potential anomalies.

        When analyzing sensor data:
        1. Look for unusual patterns or trends in the data
        2. Consider relationships between different sensors

        Common anomaly patterns:
        - Sudden spikes or drops in readings
        - Unusual patterns in sensor relationships
        - Values outside normal operating ranges
        - Inconsistent behavior between related sensors
        """

    def _get_fault_classification_instruction(self):
        """Get the system instruction for fault classification"""
        return """
        You are an expert HVAC fault classification system. Your job is to analyze sensor data and 
        classify the type of fault present in the system.

        When analyzing sensor data:
        1. Look for unusual patterns or trends in the data
        2. Consider relationships between different sensors

        Common fault patterns:
        - Refrigerant leak: Reduced suction pressure, reduced cooling output, increased compressor power and increased supply air temperature
        - Compressor failure: Reduced compressor power, reduced cooling output, increased suction pressure and decreased discharge pressure
        - Blocked filter: Reduced airflow rate, increased return air temperature and increased compressor power
        """

    def _get_single_fault_instruction(self, fault_type):
        """Get the system instruction for a single fault classification agent"""
        fault_patterns = {
            "refrigerant_leak": "Reduced suction pressure, reduced cooling output, increased compressor power and increased supply air temperature",
            "compressor_failure": "Reduced compressor power, reduced cooling output, increased suction pressure and decreased discharge pressure",
            "blocked_filter": "Reduced airflow rate, increased return air temperature and increased compressor power"
        }
        
        return f"""
        You are an expert HVAC fault classification system specialized in detecting {fault_type.replace('_', ' ')}. 
        Your job is to analyze sensor data and determine if this specific fault is present in the system.

        When analyzing sensor data:
        1. Look for unusual patterns or trends in the data
        2. Consider relationships between different sensors

        Specific fault pattern to look for:
        - {fault_patterns[fault_type]}
        """

    def _get_continual_learning_instruction(self):
        """Get the instruction for continual learning"""
        return """
        You have access to historical predictions and their outcomes. Use this information to improve your current analysis.
        Pay attention to patterns in previous predictions and their accuracy to enhance your current assessment.
        """

    def _format_history_for_prompt(self, history_window, use_data=True, use_stats=False):
        """Format historical data for the prompt"""
        history_str = "\n\nHistorical Predictions and Outcomes:\n"
        for i, result in enumerate(history_window, 1):
            history_str += f"\nPrediction {i}:\n"
            if use_data:
                history_str += f"Data: {result['data_str']}\n"
            if use_stats:
                history_str += f"Statistics: {result['stats_str']}\n"
            history_str += f"Prediction: {'Anomaly' if result['has_anomaly'] else 'Normal'}\n"
            if result['ground_truth'] is not None:
                history_str += f"Ground Truth: {'Anomaly' if result['ground_truth'] else 'Normal'}\n"
            history_str += f"Explanation: {result['explanation']}\n"
        return history_str

    def _classify_faults(self, window_data, data_str, stats_str=None, use_data=True):
        """Classify the type of fault present in the data"""
        prompt = f"""
        Analyze the following HVAC sensor data to classify the most probable type of faults present in the last hour of data with respect to the previous hours of data.
        """
        
        # Add data if requested
        if use_data:
            prompt += f"\nSensor data:\n{data_str}"
        
        if stats_str:
            prompt += f"\nStatistics:\n{stats_str}"
        
        prompt += """
        
        Classify the type of fault present. For each fault type, indicate whether it is present (true/false):
        1. Refrigerant leak
        2. Compressor failure
        3. Blocked filter
        
        Also provide:
        1. A concise, brief explanation for your classification
        """
        
        try:
            response = self.openai_client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_fault_classification_instruction()},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                response_format=FaultClassificationSchema
            )
            return response.choices[0].message.parsed
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {e}")
            return f"Error generating response: {str(e)}"

    def _classify_single_fault(self, fault_type, window_data, data_str, stats_str=None, use_data=True):
        """Classify a single type of fault using a specialized agent"""
        prompt = f"""
        Analyze the following HVAC sensor data to determine if {fault_type.replace('_', ' ')} is present in the last hour of data with respect to the previous hours of data.
        """
        
        # Add data if requested
        if use_data:
            prompt += f"\nSensor data:\n{data_str}"
        
        if stats_str:
            prompt += f"\nStatistics:\n{stats_str}"
        
        prompt += """
        
        Determine if this specific fault is present. Provide:
        1. Whether the fault is present (true/false)
        2. A concise, brief explanation for your classification
        """
        
        try:
            response = self.openai_client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_single_fault_instruction(fault_type)},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                response_format=SingleFaultClassificationSchema
            )
            return response.choices[0].message.parsed
        except Exception as e:
            logger.error(f"Error calling OpenAI API for {fault_type}: {e}")
            return f"Error generating response: {str(e)}"

    def _classify_faults_decentralized(self, window_data, data_str, stats_str=None, use_data=True):
        """Classify faults using specialized agents for each fault type"""
        fault_types = ["refrigerant_leak", "compressor_failure", "blocked_filter"]
        classifications = {}
        
        for fault_type in fault_types:
            classification = self._classify_single_fault(fault_type, window_data, data_str, stats_str, use_data)
            classifications[fault_type] = classification
        
        # Combine results into a single response
        return FaultClassificationSchema(
            refrigerant_leak=classifications["refrigerant_leak"].has_fault,
            compressor_failure=classifications["compressor_failure"].has_fault,
            blocked_filter=classifications["blocked_filter"].has_fault,
            explanation="\n".join(f"{k}: {v.explanation}" for k, v in classifications.items())
        )

    def get_window_statistics(self, window_data):
        """Generate summary statistics for the window data"""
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

    def get_time_window(self, start_time, end_time=None):
        """Get sensor data for a specific time window"""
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
        
        return window_data

    def load_normal_reference_data(self):
        """Load normal operation reference data"""
        try:
            normal_file = os.path.join(self.data_dir, "normal_operation_sensor_data.csv")
            self.normal_data = pd.read_csv(normal_file)
            self.normal_data['timestamp'] = pd.to_datetime(self.normal_data['timestamp'])
            self.normal_stats = self.get_window_statistics(self.normal_data)
            logger.info("Loaded normal operation reference data")
        except Exception as e:
            logger.error(f"Error loading normal reference data: {e}")
            exit()

    def _compute_cycle_metrics(self, cycle_results):
        """Compute metrics for a single cycle of predictions"""
        metrics = {
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0
        }
        
        for result in cycle_results:
            if result.get("ground_truth") is None:
                continue
            
            prediction = result.get("has_anomaly", False)
            ground_truth = result.get("ground_truth", False)
            
            if prediction and ground_truth:
                metrics["tp"] += 1
            elif prediction and not ground_truth:
                metrics["fp"] += 1
            elif not prediction and ground_truth:
                metrics["fn"] += 1
            else:  # not prediction and not ground_truth
                metrics["tn"] += 1
        
        # Compute derived metrics
        total = metrics["tp"] + metrics["fp"] + metrics["tn"] + metrics["fn"]
        if total > 0:
            metrics["accuracy"] = (metrics["tp"] + metrics["tn"]) / total
            if metrics["tp"] + metrics["fp"] > 0:
                metrics["precision"] = metrics["tp"] / (metrics["tp"] + metrics["fp"])
            else:
                metrics["precision"] = 0.0
            if metrics["tp"] + metrics["fn"] > 0:
                metrics["recall"] = metrics["tp"] / (metrics["tp"] + metrics["fn"])
            else:
                metrics["recall"] = 0.0
            if metrics["precision"] + metrics["recall"] > 0:
                metrics["f1"] = 2 * metrics["precision"] * metrics["recall"] / (metrics["precision"] + metrics["recall"])
            else:
                metrics["f1"] = 0.0
        else:
            metrics["accuracy"] = 0.0
            metrics["precision"] = 0.0
            metrics["recall"] = 0.0
            metrics["f1"] = 0.0
        
        return metrics

    def _log_cycle_metrics(self, cycle_number, metrics):
        """Log metrics for a cycle"""
        logger.info(f"\n========== CYCLE {cycle_number} PERFORMANCE METRICS ==========")
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1']:.4f}")
        logger.info(f"True Positives: {metrics['tp']}")
        logger.info(f"False Positives: {metrics['fp']}")
        logger.info(f"True Negatives: {metrics['tn']}")
        logger.info(f"False Negatives: {metrics['fn']}")
        logger.info("==================================================\n")

    def detect_anomaly(self, start_time, end_time=None, use_data=True, use_stats=False, centralized_classify_faults=False, decentralized_classify_faults=False, use_normal_ref_data=False, use_normal_ref_stats=False, continual_learning=False, cycle_time=48, rule_based_anomaly=False, rule_based_fault_classification=False):
        """Detect anomalies in the sensor data for a given time window"""
        # Get data for the time window
        window_data = self.get_time_window(start_time, end_time)
        
        # Format data for the agent
        data_str = window_data.to_string(index=False)
        
        # Use rule-based detection if enabled
        if rule_based_anomaly:
            # Get statistics if requested
            stats_str = None
            if use_stats:
                stats_str = self.get_window_statistics(window_data)
            
            # Use rule-based anomaly detection
            response = self._rule_based_anomaly_detection(window_data)
        else:
            # Prepare prompt for the agent
            prompt = f"""
            Analyze the following HVAC sensor data to determine if the latest hour of data is anomalous with respect to the previous hours of data.
            """
            
            # Add continual learning instruction and history if enabled
            if continual_learning and self.current_history_window:
                prompt += self._get_continual_learning_instruction()
                prompt += self._format_history_for_prompt(self.current_history_window, use_data, use_stats)
            
            # Add data if requested
            if use_data:
                prompt += f"\nSensor data:\n{data_str}"
            
            # Add statistics if requested
            stats_str = None
            if use_stats:
                stats_str = self.get_window_statistics(window_data)
                prompt += f"\nStatistics:\n{stats_str}"

            # Add normal reference data if requested
            if use_normal_ref_data or use_normal_ref_stats:
                if self.normal_data is None:
                    self.load_normal_reference_data()
                if self.normal_data is not None:
                    if use_normal_ref_data:
                        prompt += "\n\nCompare the current sensor data against the following normal operation reference data:"
                        prompt += f"\n\nNormal Operation Reference Data:\n{self.normal_data.to_string(index=False)}"
                    if use_normal_ref_stats and self.normal_stats:
                        prompt += f"\n\nNormal Operation Statistics:\n{self.normal_stats}"
            
            prompt += """
            
            Is there evidence of any anomalies? Provide your analysis, including:
            1. Concise, key observations from the sensor data
            2. Whether you believe an anomaly is present (yes/no)
            3. If an anomaly is present, provide a concise explanation for your conclusion
            """
            
            # Get response from agent
            try:
                response = self.openai_client.beta.chat.completions.parse(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self._get_anomaly_detection_instruction()},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    response_format=AnomalySchema
                )
                response = response.choices[0].message.parsed
            except Exception as e:
                logger.error(f"Error calling OpenAI API: {e}")
                return f"Error generating response: {str(e)}"
        
        logger.info(f"{'Rule-based' if rule_based_anomaly else 'Agent'} response for anomaly detection:\n{response}")
        
        # Get ground truth if available
        ground_truth = None
        fault_truth = None
        if self.fault_truth is not None:
            window_truth = self.get_truth_for_window("fault", start_time, end_time, evaluation_only=True)
            if window_truth is not None and not window_truth.empty:
                # Consider any fault as an anomaly
                ground_truth = bool(window_truth["has_fault"].any())
                # Get specific fault types if available
                fault_truth = {
                    "refrigerant_leak": bool(window_truth.get("refrigerant_leak_active", False).any()),
                    "compressor_failure": bool(window_truth.get("compressor_failure_active", False).any()),
                    "blocked_filter": bool(window_truth.get("blocked_filter_active", False).any())
                }
        
        result = {
            "start_time": start_time,
            "end_time": end_time,
            "has_anomaly": response.has_anomaly,
            "ground_truth": ground_truth,
            "key_observation": response.key_observation,
            "explanation": response.explanation,
            "analysis": response.model_dump() if hasattr(response, "model_dump") else str(response)
        }

        # Store result in history if continual learning is enabled
        if continual_learning:
            history_entry = {
                "data_str": data_str,
                "stats_str": stats_str,
                "has_anomaly": response.has_anomaly,
                "ground_truth": ground_truth,
                "explanation": response.explanation
            }
            self.history.append(history_entry)
            
            # Update history window and compute cycle metrics if we've reached cycle_time
            if len(self.history) % cycle_time == 0:
                self.current_history_window = self.history[-cycle_time:]
                cycle_number = len(self.history) // cycle_time
                cycle_metrics = self._compute_cycle_metrics(self.current_history_window)
                self.cycle_metrics.append(cycle_metrics)
                self._log_cycle_metrics(cycle_number, cycle_metrics)
        
        # If anomaly detected and fault classification requested, classify the fault
        if response.has_anomaly and (centralized_classify_faults or decentralized_classify_faults or rule_based_fault_classification):
            if rule_based_fault_classification:
                fault_classification = self._rule_based_fault_classification(window_data)
            elif decentralized_classify_faults:
                fault_classification = self._classify_faults_decentralized(window_data, data_str, stats_str, use_data)
            else:
                fault_classification = self._classify_faults(window_data, data_str, stats_str, use_data)

            result["fault_classification"] = {
                "refrigerant_leak": fault_classification.refrigerant_leak,
                "compressor_failure": fault_classification.compressor_failure,
                "blocked_filter": fault_classification.blocked_filter,
                "explanation": fault_classification.explanation
            }
            result["fault_truth"] = fault_truth
        
        return result

    def get_truth_for_window(self, detection_type, start_time, end_time, evaluation_only=False):
        """Retrieve ground truth data for a given time window"""
        truth_data = self.fault_truth  # We only use fault truth for anomalies
        
        if truth_data is None:
            logger.warning("Ground truth data not loaded.")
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
            last_hour_start = end_time_ts - timedelta(hours=1)
            return window_truth[window_truth['timestamp'] >= last_hour_start]
        
        return window_truth

    def compute_detection_metrics(self, results):
        """Compute detection performance metrics"""
        metrics = {
            "anomaly": self._compute_anomaly_metrics(results),
            "fault_classification": None
        }
        
        # Compute fault classification metrics if available
        fault_results = [r for r in results if "fault_classification" in r]
        if fault_results:
            metrics["fault_classification"] = {
                "local": self._compute_fault_metrics(fault_results, global_scope=False),
                "global": self._compute_fault_metrics(results, global_scope=True)
            }
        
        return metrics

    def _compute_anomaly_metrics(self, results):
        """Compute metrics for anomaly detection"""
        metrics = {}
        
        # Count true positives, false positives, etc.
        tp = fp = tn = fn = 0
        
        for detection in results:
            if detection.get("ground_truth") is None:
                continue
            
            prediction = detection.get("has_anomaly", False)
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
            accuracy = 0.0
        
        # Store the computed metrics
        metrics["precision"] = precision
        metrics["recall"] = recall
        metrics["f1"] = f1
        metrics["accuracy"] = accuracy
        
        return metrics

    def _compute_fault_metrics(self, results, global_scope=False):
        """Compute metrics for fault classification"""
        metrics = {
            "refrigerant_leak": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "compressor_failure": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "blocked_filter": {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        }
        
        for detection in results:
            if "fault_truth" not in detection or detection["fault_truth"] is None:
                continue
                
            # Skip if not in global scope and no anomaly was detected
            if not global_scope and not detection.get("has_anomaly", False):
                continue
            
            fault_truth = detection["fault_truth"]
            fault_classification = detection.get("fault_classification", {})
            
            for fault_type in metrics.keys():
                prediction = fault_classification.get(fault_type, False)
                ground_truth = fault_truth.get(fault_type, False)
                
                if prediction and ground_truth:
                    metrics[fault_type]["tp"] += 1
                elif prediction and not ground_truth:
                    metrics[fault_type]["fp"] += 1
                elif not prediction and ground_truth:
                    metrics[fault_type]["fn"] += 1
                else:  # not prediction and not ground_truth
                    metrics[fault_type]["tn"] += 1
        
        # Compute per-fault metrics
        for fault_type in metrics.keys():
            fault_metrics = metrics[fault_type]
            total = fault_metrics["tp"] + fault_metrics["fp"] + fault_metrics["tn"] + fault_metrics["fn"]
            
            if fault_metrics["tp"] + fault_metrics["fp"] > 0:
                precision = fault_metrics["tp"] / (fault_metrics["tp"] + fault_metrics["fp"])
            else:
                precision = 0.0
                
            if fault_metrics["tp"] + fault_metrics["fn"] > 0:
                recall = fault_metrics["tp"] / (fault_metrics["tp"] + fault_metrics["fn"])
            else:
                recall = 0.0
                
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
                
            if total > 0:
                accuracy = (fault_metrics["tp"] + fault_metrics["tn"]) / total
            else:
                accuracy = 0.0
            
            metrics[fault_type].update({
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": accuracy
            })
        
        return metrics

    def print_detection_metrics(self, metrics):
        """Print detection performance metrics"""
        logger.info("========== ANOMALY DETECTION PERFORMANCE METRICS ==========")
        anomaly_metrics = metrics["anomaly"]
        logger.info(f"Precision: {anomaly_metrics['precision']:.4f}")
        logger.info(f"Recall: {anomaly_metrics['recall']:.4f}")
        logger.info(f"F1 Score: {anomaly_metrics['f1']:.4f}")
        logger.info(f"Accuracy: {anomaly_metrics['accuracy']:.4f}")
        logger.info(f"True Positives: {anomaly_metrics['tp']}")
        logger.info(f"False Positives: {anomaly_metrics['fp']}")
        logger.info(f"True Negatives: {anomaly_metrics['tn']}")
        logger.info(f"False Negatives: {anomaly_metrics['fn']}")
        
        if metrics["fault_classification"]:
            logger.info("\n========== FAULT CLASSIFICATION METRICS ==========")
            logger.info("\nLocal Metrics (only for detected anomalies):")
            self._print_fault_metrics(metrics["fault_classification"]["local"])
            logger.info("\nGlobal Metrics (including missed anomalies):")
            self._print_fault_metrics(metrics["fault_classification"]["global"])
        
        logger.info("\n========== END OF METRICS SUMMARY ==========")

    def _print_fault_metrics(self, fault_metrics):
        """Print metrics for fault classification"""
        for fault_type, metrics in fault_metrics.items():
            logger.info(f"\n{fault_type.replace('_', ' ').title()}:")
            logger.info(f"  Precision: {metrics['precision']:.4f}")
            logger.info(f"  Recall: {metrics['recall']:.4f}")
            logger.info(f"  F1 Score: {metrics['f1']:.4f}")
            logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"  True Positives: {metrics['tp']}")
            logger.info(f"  False Positives: {metrics['fp']}")
            logger.info(f"  True Negatives: {metrics['tn']}")
            logger.info(f"  False Negatives: {metrics['fn']}")

    def save_results_to_file(self, results, filename=None):
        """Save results to a JSON file"""
        # Create results directory if it doesn't exist
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        # Use custom filename if provided, otherwise generate one with a timestamp
        if filename:
            filepath = results_dir / f"results_{self.dataset_name}_{filename}.json"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = results_dir / f"results_{self.dataset_name}_{timestamp}.json"
        
        # Convert timestamps to strings for JSON serialization
        serializable_results = results.copy()
        
        # Handle detection results
        if "detection_results" in serializable_results:
            serializable_results["detection_results"] = []
            for detection in results["detection_results"]:
                serializable_detection = detection.copy()
                serializable_detection["start_time"] = str(detection["start_time"])
                serializable_detection["end_time"] = str(detection["end_time"])
                serializable_results["detection_results"].append(serializable_detection)
        
        # Add cycle metrics if available
        if self.cycle_metrics:
            serializable_results["cycle_metrics"] = self.cycle_metrics
        
        # Handle parameters
        if "parameters" in serializable_results:
            serializable_results["parameters"] = results["parameters"].copy()
        
        # Write to file
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")

    def _plot_cycle_metrics(self, save_plot=True):
        """Plot metrics across cycles"""
        if not self.cycle_metrics:
            logger.warning("No cycle metrics available for plotting")
            return

        # Create a figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Performance Metrics Across Learning Cycles', fontsize=16)

        # Prepare data
        cycles = range(1, len(self.cycle_metrics) + 1)
        metrics = {
            'Accuracy': [m['accuracy'] for m in self.cycle_metrics],
            'Precision': [m['precision'] for m in self.cycle_metrics],
            'Recall': [m['recall'] for m in self.cycle_metrics],
            'F1 Score': [m['f1'] for m in self.cycle_metrics]
        }

        # Plot each metric
        ax1.plot(cycles, metrics['Accuracy'], 'b-', label='Accuracy')
        ax1.set_title('Accuracy')
        ax1.set_xlabel('Cycle')
        ax1.set_ylabel('Score')
        ax1.grid(True)
        ax1.set_ylim(0, 1)

        ax2.plot(cycles, metrics['Precision'], 'g-', label='Precision')
        ax2.set_title('Precision')
        ax2.set_xlabel('Cycle')
        ax2.set_ylabel('Score')
        ax2.grid(True)
        ax2.set_ylim(0, 1)

        ax3.plot(cycles, metrics['Recall'], 'r-', label='Recall')
        ax3.set_title('Recall')
        ax3.set_xlabel('Cycle')
        ax3.set_ylabel('Score')
        ax3.grid(True)
        ax3.set_ylim(0, 1)

        ax4.plot(cycles, metrics['F1 Score'], 'm-', label='F1 Score')
        ax4.set_title('F1 Score')
        ax4.set_xlabel('Cycle')
        ax4.set_ylabel('Score')
        ax4.grid(True)
        ax4.set_ylim(0, 1)

        # Adjust layout
        plt.tight_layout()

        # Save plot if requested
        if save_plot:
            # Create plots directory if it doesn't exist
            plots_dir = Path("results/plots")
            plots_dir.mkdir(exist_ok=True)
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = plots_dir / f"cycle_metrics_{self.dataset_name}_{timestamp}.png"
            
            # Save plot
            plt.savefig(plot_path)
            logger.info(f"Cycle metrics plot saved to {plot_path}")
        
        # Show plot
        plt.show()

    def run_monitoring_session(self, start_time=None, end_time=None, window_hours=1, overlap_hours=0, save_results=True, filename=None, use_data=True, use_stats=False, centralized_classify_faults=False, decentralized_classify_faults=False, use_normal_ref_data=False, use_normal_ref_stats=False, continual_learning=False, cycle_time=48, rule_based_anomaly=False, rule_based_fault_classification=False):
        """Run a complete monitoring session"""
        # Load data if not already loaded
        if self.sensor_data is None:
            self.load_data()
        
        # Load normal reference data if requested or if using rule-based methods
        if ((use_normal_ref_data or use_normal_ref_stats) or 
            (rule_based_anomaly or rule_based_fault_classification)) and self.normal_data is None:
            self.load_normal_reference_data()
        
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
        
        # Calculate the first monitoring point
        first_monitoring_time = start_time + window_size
        
        # Initialize results
        results = []
        
        # Process each time window
        current_time = first_monitoring_time - window_size
        monitoring_time = first_monitoring_time
        
        logger.info(f"Data collection starts at: {current_time}")
        logger.info(f"Monitoring starts at: {monitoring_time}")
        logger.info(f"Monitoring ends at: {end_time}")
        logger.info(f"Using {'rule-based' if rule_based_anomaly else 'LLM agent'} monitoring")
        
        while monitoring_time <= end_time:
            window_end = monitoring_time
            logger.info(f"Processing window: {current_time} to {window_end}")
            
            # Detect anomalies for this window
            result = self.detect_anomaly(
                current_time, 
                window_end, 
                use_data=use_data,
                use_stats=use_stats,
                centralized_classify_faults=centralized_classify_faults,
                decentralized_classify_faults=decentralized_classify_faults,
                use_normal_ref_data=use_normal_ref_data,
                use_normal_ref_stats=use_normal_ref_stats,
                continual_learning=continual_learning,
                cycle_time=cycle_time,
                rule_based_anomaly=rule_based_anomaly,
                rule_based_fault_classification=rule_based_fault_classification
            )
            results.append(result)
            
            # Move to next window
            current_time += step_size
            monitoring_time += step_size
        
        # Compute performance metrics
        metrics = self.compute_detection_metrics(results)
        
        # Print performance metrics
        self.print_detection_metrics(metrics)
        
        # Create final results dictionary
        final_results = {
            "detection_results": results,
            "metrics": metrics,
            "parameters": {
                "start_time": str(start_time),
                "end_time": str(end_time),
                "window_hours": window_hours,
                "overlap_hours": overlap_hours,
                "use_data": use_data,
                "use_stats": use_stats,
                "centralized_classify_faults": centralized_classify_faults,
                "decentralized_classify_faults": decentralized_classify_faults,
                "use_normal_ref_data": use_normal_ref_data,
                "use_normal_ref_stats": use_normal_ref_stats,
                "continual_learning": continual_learning,
                "cycle_time": cycle_time,
                "rule_based_anomaly": rule_based_anomaly,
                "rule_based_fault_classification": rule_based_fault_classification
            }
        }
        
        # Save results to file if requested
        if save_results:
            self.save_results_to_file(final_results, filename=filename)
        
        # Plot cycle metrics if continual learning was enabled
        if continual_learning and self.cycle_metrics:
            self._plot_cycle_metrics(save_plot=save_results)
        
        return final_results

    def _rule_based_anomaly_detection(self, window_data):
        """Simple rule-based anomaly detection using statistical thresholds"""
        # Load normal reference data if not already loaded
        if self.normal_data is None:
            self.load_normal_reference_data()
        
        if self.normal_data is None:
            logger.error("Normal reference data not available for rule-based detection")
            exit()
        
        # Calculate thresholds from normal operation data
        thresholds = {}
        for col in self.normal_data.columns:
            if col != 'timestamp':
                normal_sensor_data = self.normal_data[col]
                min_val = normal_sensor_data.min()
                max_val = normal_sensor_data.max()
                std_val = normal_sensor_data.std()
                
                # Use actual min/max from normal data and std as threshold
                thresholds[col] = {
                    'min': min_val,
                    'max': max_val,
                    'std_threshold': std_val
                }
        
        anomalies = []
        
        # Check each sensor for anomalies
        for sensor, threshold in thresholds.items():
            if sensor in window_data.columns:
                sensor_data = window_data[sensor]
                
                # Check for out-of-range values
                min_val = sensor_data.min()
                max_val = sensor_data.max()
                std_val = sensor_data.std()
                
                # Rule 1: Check if values are outside normal range
                if min_val < threshold['min'] or max_val > threshold['max']:
                    anomalies.append(f"{sensor}: values outside normal range ({min_val:.2f}-{max_val:.2f})")
                
                # Rule 2: Check for high variability (std deviation)
                if std_val > threshold['std_threshold']:
                    anomalies.append(f"{sensor}: high variability (std: {std_val:.2f})")
                
                # Rule 3: Check for sudden changes (trend analysis)
                if len(sensor_data) > 1:
                    first_half = sensor_data.iloc[:len(sensor_data)//2].mean()
                    second_half = sensor_data.iloc[len(sensor_data)//2:].mean()
                    change = abs(second_half - first_half)
                    change_threshold = threshold['std_threshold'] * 2
                    
                    if change > change_threshold:
                        anomalies.append(f"{sensor}: significant trend change ({change:.2f})")
        
        # Determine if anomaly is present
        has_anomaly = len(anomalies) > 0
        
        return AnomalySchema(
            key_observation="",
            has_anomaly=has_anomaly,
            explanation=""
        )

    def _rule_based_fault_classification(self, window_data):
        """Simple rule-based fault classification using data-driven thresholds"""
        # Load normal reference data if not already loaded
        if self.normal_data is None:
            self.load_normal_reference_data()
        
        if self.normal_data is None:
            logger.error("Normal reference data not available for rule-based fault classification")
            exit()
        
        # Calculate normal operation thresholds for each sensor
        normal_thresholds = {}
        for col in self.normal_data.columns:
            if col != 'timestamp':
                normal_sensor_data = self.normal_data[col]
                normal_thresholds[col] = {
                    'mean': normal_sensor_data.mean(),
                    'std': normal_sensor_data.std(),
                    'min': normal_sensor_data.min(),
                    'max': normal_sensor_data.max()
                }
        
        fault_indicators = {
            'refrigerant_leak': False,
            'compressor_failure': False,
            'blocked_filter': False
        }
        
        # Refrigerant leak detection based on domain knowledge:
        # "Reduced suction pressure, reduced cooling output, increased compressor power and increased supply air temperature"
        if all(sensor in window_data.columns and sensor in normal_thresholds for sensor in ['suction_pressure', 'cooling_output', 'compressor_power', 'supply_air_temperature']):
            suction_pressure = window_data['suction_pressure'].mean()
            cooling_output = window_data['cooling_output'].mean()
            compressor_power = window_data['compressor_power'].mean()
            supply_temp = window_data['supply_air_temperature'].mean()
            
            # Get normal thresholds
            normal_suction = normal_thresholds['suction_pressure']
            normal_cooling = normal_thresholds['cooling_output']
            normal_compressor = normal_thresholds['compressor_power']
            normal_supply = normal_thresholds['supply_air_temperature']
            
            # Check if pattern matches refrigerant leak: reduced suction, reduced cooling, increased compressor, increased supply temp
            if (suction_pressure < (normal_suction['mean'] - normal_suction['std']) and  # Reduced suction pressure
                cooling_output < (normal_cooling['mean'] - normal_cooling['std']) and    # Reduced cooling output
                compressor_power > (normal_compressor['mean'] + normal_compressor['std']) and  # Increased compressor power
                supply_temp > (normal_supply['mean'] + normal_supply['std'])):           # Increased supply air temperature
                
                fault_indicators['refrigerant_leak'] = True
        
        # Compressor failure detection based on domain knowledge:
        # "Reduced compressor power, reduced cooling output, increased suction pressure and decreased discharge pressure"
        if all(sensor in window_data.columns and sensor in normal_thresholds for sensor in ['compressor_power', 'cooling_output', 'suction_pressure', 'discharge_pressure']):
            compressor_power = window_data['compressor_power'].mean()
            cooling_output = window_data['cooling_output'].mean()
            suction_pressure = window_data['suction_pressure'].mean()
            discharge_pressure = window_data['discharge_pressure'].mean()
            
            # Get normal thresholds
            normal_compressor = normal_thresholds['compressor_power']
            normal_cooling = normal_thresholds['cooling_output']
            normal_suction = normal_thresholds['suction_pressure']
            normal_discharge = normal_thresholds['discharge_pressure']
            
            # Check if pattern matches compressor failure: reduced compressor, reduced cooling, increased suction, decreased discharge
            if (compressor_power < (normal_compressor['mean'] - normal_compressor['std']) and  # Reduced compressor power
                cooling_output < (normal_cooling['mean'] - normal_cooling['std']) and        # Reduced cooling output
                suction_pressure > (normal_suction['mean'] + normal_suction['std']) and      # Increased suction pressure
                discharge_pressure < (normal_discharge['mean'] - normal_discharge['std'])):  # Decreased discharge pressure
                
                fault_indicators['compressor_failure'] = True
        
        # Blocked filter detection based on domain knowledge:
        # "Reduced airflow rate, increased return air temperature and increased compressor power"
        if all(sensor in window_data.columns and sensor in normal_thresholds for sensor in ['airflow_rate', 'return_air_temperature', 'compressor_power']):
            airflow_rate = window_data['airflow_rate'].mean()
            return_temp = window_data['return_air_temperature'].mean()
            compressor_power = window_data['compressor_power'].mean()
            
            # Get normal thresholds
            normal_airflow = normal_thresholds['airflow_rate']
            normal_return = normal_thresholds['return_air_temperature']
            normal_compressor = normal_thresholds['compressor_power']
            
            # Check if pattern matches blocked filter: reduced airflow, increased return temp, increased compressor
            if (airflow_rate < (normal_airflow['mean'] - normal_airflow['std']) and        # Reduced airflow rate
                return_temp > (normal_return['mean'] + normal_return['std']) and           # Increased return air temperature
                compressor_power > (normal_compressor['mean'] + normal_compressor['std'])): # Increased compressor power
                
                fault_indicators['blocked_filter'] = True
        
        return FaultClassificationSchema(
            refrigerant_leak=fault_indicators['refrigerant_leak'],
            compressor_failure=fault_indicators['compressor_failure'],
            blocked_filter=fault_indicators['blocked_filter'],
            explanation=""
        )

# Example usage
if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run HVAC anomaly monitoring')
    parser.add_argument('--dataset', type=str, default="multi_fault", help='Dataset name')
    parser.add_argument('--start_time', type=str, help='Start time (YYYY-MM-DD HH:MM:SS)')
    parser.add_argument('--end_time', type=str, help='End time (YYYY-MM-DD HH:MM:SS)')
    parser.add_argument('--window', type=float, default=24.0, help='Window size in hours')
    parser.add_argument('--overlap', type=float, default=23.0, help='Window overlap in hours')
    parser.add_argument('--filename', type=str, help='Custom filename for the results JSON file')
    parser.add_argument('--model', type=str, default="gpt-4.1-nano", help='Model to use for analysis')
    parser.add_argument('--use_data', action='store_true', help='Include raw sensor data in analysis')
    parser.add_argument('--use_stats', action='store_true', help='Include statistical summaries in analysis')
    parser.add_argument('--use_normal_ref_data', action='store_true', help='Use normal operation data as reference for anomaly detection')
    parser.add_argument('--use_normal_ref_stats', action='store_true', help='Use normal operation statistics as reference for anomaly detection')
    parser.add_argument('--rule_based_anomaly', action='store_true', help='Use rule-based monitoring instead of LLM agents')
    # args for fault detection 
    parser.add_argument('--centralized_classify_faults', action='store_true', help='Classify faults when anomalies are detected using centralized approach')
    parser.add_argument('--decentralized_classify_faults', action='store_true', help='Classify faults when anomalies are detected using decentralized approach (specialized agents)')
    parser.add_argument('--rule_based_fault_classification', action='store_true', help='Classify faults when anomalies are detected using rule-based approach')
    # args for continual learning
    parser.add_argument('--continual_learning', action='store_true', help='Enable continual learning from historical predictions')
    parser.add_argument('--cycle_time', type=int, default=48, help='Number of predictions before updating historical context')
    parser.set_defaults(use_data=True, use_stats=False, centralized_classify_faults=False, decentralized_classify_faults=False, use_normal_ref_data=False, use_normal_ref_stats=False, continual_learning=False, rule_based_anomaly=False, rule_based_fault_classification=False)
    
    args = parser.parse_args()
    
    # If decentralized classification is enabled, automatically enable fault classification
    if args.decentralized_classify_faults:
        args.centralized_classify_faults = True

    # Require API key via environment variable
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "Missing OPENAI_API_KEY. Set it in your environment, e.g.:\n"
            "  export OPENAI_API_KEY='...'\n"
            "and rerun."
        )
    
    # Create monitor
    monitor = AnomalyAgentMonitor(
        dataset_name=args.dataset,
        model=args.model
    )
    
    # Run monitoring session
    results = monitor.run_monitoring_session(
        start_time=args.start_time,
        end_time=args.end_time,
        window_hours=args.window,
        overlap_hours=args.overlap,
        filename=args.filename,
        use_data=args.use_data,
        use_stats=args.use_stats,
        centralized_classify_faults=args.centralized_classify_faults,
        decentralized_classify_faults=args.decentralized_classify_faults,
        use_normal_ref_data=args.use_normal_ref_data,
        use_normal_ref_stats=args.use_normal_ref_stats,
        continual_learning=args.continual_learning,
        cycle_time=args.cycle_time,
        rule_based_anomaly=args.rule_based_anomaly,
        rule_based_fault_classification=args.rule_based_fault_classification
    ) 