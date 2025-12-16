import numpy as np
import pandas as pd
import yaml
from datetime import datetime, timedelta
import os

class HVACSimulation:
    def __init__(self, config=None, config_file=None):
        """
        Initialize HVAC system simulation
        
        Parameters:
        -----------
        config: dict
            Configuration dictionary
        config_file: str
            Path to YAML configuration file
        """
        # Load configuration
        if config_file:
            with open(config_file, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = config or {}
        
        # Set simulation parameters
        sim_config = self.config.get('simulation', {})
        self.duration_days = sim_config.get('duration_days', 30)
        self.sampling_interval_minutes = sim_config.get('sampling_interval_minutes', 5)
        self.seed = sim_config.get('seed', 42)
        self.output_prefix = sim_config.get('output_prefix', 'hvac_simulation')
        
        np.random.seed(self.seed)
        
        # Initialize system parameters
        sys_config = self.config.get('system', {})
        self.params = {
            'ambient_temp_mean': sys_config.get('ambient_temp_mean', 25.0),
            'ambient_temp_amplitude': sys_config.get('ambient_temp_amplitude', 5.0),
            'target_temp': sys_config.get('target_temp', 22.0),
            'thermal_mass': sys_config.get('thermal_mass', 0.8),
            'cooling_capacity': sys_config.get('cooling_capacity', 10.0),
            'nominal_power': sys_config.get('nominal_power', 3.5),
            'cop': sys_config.get('cop', 3.0),
        }
        
        # Initialize sensor noise levels
        noise_config = self.config.get('sensor_noise', {})
        self.sensor_noise = {
            'temp_sensor': noise_config.get('temp_sensor', 0.2),
            'pressure_sensor': noise_config.get('pressure_sensor', 0.05),
            'power_sensor': noise_config.get('power_sensor', 0.1),
            'flow_sensor': noise_config.get('flow_sensor', 0.2),
        }
        
        # Initialize timestamps
        self.timestamps = self._generate_timestamps()
        
        # Initialize empty dataframe for sensor readings
        self.sensor_data = None
        
        # Fault and drift configuration
        self.faults = []
        self.drifts = []
        
        # Load faults and drifts from config
        self._load_faults_from_config()
        self._load_drifts_from_config()
    
    def _generate_timestamps(self):
        """Generate timestamp array for the simulation period"""
        start_time = datetime(2023, 1, 1)
        end_time = start_time + timedelta(days=self.duration_days)
        
        total_minutes = self.duration_days * 24 * 60
        num_samples = total_minutes // self.sampling_interval_minutes + 1
        
        return [start_time + timedelta(minutes=i*self.sampling_interval_minutes) 
                for i in range(num_samples)]
    
    def _load_faults_from_config(self):
        """Load fault configurations from config file"""
        faults_config = self.config.get('faults', [])
        start_time = datetime(2023, 1, 1)  # Base start time
        
        for fault in faults_config:
            fault_start = start_time + timedelta(days=fault.get('start_day', 0))
            
            # Handle duration (None for permanent faults)
            duration_days = fault.get('duration_days')
            fault_end = None if duration_days is None else fault_start + timedelta(days=duration_days)
            
            self.add_fault(
                fault_type=fault.get('type'),
                start_time=fault_start,
                end_time=fault_end,
                severity=fault.get('severity', 1.0),
                onset_pattern=fault.get('onset_pattern', 'step')
            )
    
    def _load_drifts_from_config(self):
        """Load drift configurations from config file"""
        drifts_config = self.config.get('drifts', [])
        start_time = datetime(2023, 1, 1)  # Base start time
        
        for drift in drifts_config:
            drift_start = start_time + timedelta(days=drift.get('start_day', 0))
            
            # Handle duration (None for permanent drift)
            duration_days = drift.get('duration_days')
            drift_end = None if duration_days is None else drift_start + timedelta(days=duration_days)
            
            self.add_sensor_drift(
                sensor_id=drift.get('sensor_id'),
                drift_type=drift.get('type'),
                magnitude=drift.get('magnitude', 0.5),
                start_time=drift_start,
                end_time=drift_end
            )
    
    def add_fault(self, fault_type, start_time, end_time=None, severity=1.0, onset_pattern='step'):
        """
        Add a fault event to the simulation
        
        Parameters:
        -----------
        fault_type: str
            Type of fault ('refrigerant_leak', 'compressor_failure', etc.)
        start_time: datetime
            When the fault begins
        end_time: datetime or None
            When the fault ends (None for permanent faults)
        severity: float
            Severity factor (0.0 to 1.0)
        onset_pattern: str
            How the fault develops ('step', 'linear', 'exponential', 'random_walk', 'sinusoidal')
        """
        if severity == 0:
            return  # Skip adding faults with zero severity
        self.faults.append({
            'type': fault_type,
            'start_time': start_time,
            'end_time': end_time,
            'severity': severity,
            'onset_pattern': onset_pattern
        })
        return self
    
    def add_sensor_drift(self, sensor_id, drift_type, magnitude, start_time, end_time=None):
        """
        Add sensor drift to the simulation
        
        Parameters:
        -----------
        sensor_id: str
            ID of the sensor affected by drift
        drift_type: str
            Type of drift ('linear', 'step', 'random_walk', 'exponential', 'sinusoidal')
        magnitude: float
            Maximum drift magnitude
        start_time: datetime
            When drift begins
        end_time: datetime or None
            When drift ends (None for permanent drift)
        """
        if magnitude == 0:
            return  # Skip adding drifts with zero magnitude
        self.drifts.append({
            'sensor_id': sensor_id,
            'type': drift_type,
            'magnitude': magnitude,
            'start_time': start_time,
            'end_time': end_time
        })
        return self
    
    def _simulate_ambient_temperature(self):
        """Simulate outdoor temperature with daily cycles"""
        days = np.array([(t - self.timestamps[0]).total_seconds() / (24*3600) 
                         for t in self.timestamps])
        
        # Daily cycle + small random variations
        temp = (self.params['ambient_temp_mean'] + 
                self.params['ambient_temp_amplitude'] * np.sin(2 * np.pi * (days - 0.25)) +
                np.random.normal(0, 0.5, len(days)))
        return temp
    
    def _simulate_normal_operation(self):
        """Simulate normal HVAC operation without faults"""
        # This is a simplified model - would be expanded in the full implementation
        n_samples = len(self.timestamps)
        
        # Outdoor temperature
        outdoor_temp = self._simulate_ambient_temperature()
        
        # Initialize arrays
        indoor_temp = np.zeros(n_samples)
        compressor_power = np.zeros(n_samples)
        cooling_output = np.zeros(n_samples)
        compressor_suction_pressure = np.zeros(n_samples)
        compressor_discharge_pressure = np.zeros(n_samples)
        supply_air_temp = np.zeros(n_samples)
        return_air_temp = np.zeros(n_samples)
        airflow_rate = np.zeros(n_samples)
        
        # Initial indoor temperature
        indoor_temp[0] = self.params['target_temp'] + 1.0

        # Initialize first row for all other variables
        cooling_needed = indoor_temp[0] > self.params['target_temp']
        if cooling_needed:
            compressor_power[0] = self.params['nominal_power']
            cooling_output[0] = self.params['cooling_capacity']
        else:
            compressor_power[0] = 0.0
            cooling_output[0] = 0.0
        compressor_power[0] += abs(np.random.normal(0, 0.05 * self.params['nominal_power']))
        compressor_suction_pressure[0] = 3.0 + 0.1 * cooling_output[0] / self.params['cooling_capacity']
        compressor_discharge_pressure[0] = 15.0 + 0.5 * cooling_output[0] / self.params['cooling_capacity']
        supply_air_temp[0] = indoor_temp[0] - (5.0 * cooling_output[0] / self.params['cooling_capacity'])
        return_air_temp[0] = indoor_temp[0] + 0.5
        airflow_rate[0] = 1000.0 if cooling_needed else 200.0
        
        # Simple thermal model simulation
        for i in range(1, n_samples):
            # Determine if cooling is needed
            cooling_needed = indoor_temp[i-1] > self.params['target_temp']
            
            # Compressor operation (simplified on/off control)
            if cooling_needed:
                compressor_power[i] = self.params['nominal_power']
                cooling_output[i] = self.params['cooling_capacity']
            else:
                compressor_power[i] = 0.0
                cooling_output[i] = 0.0
            
            # Add some noise to make it realistic
            compressor_power[i] += abs(np.random.normal(0, 0.05 * self.params['nominal_power']))            
            # Calculate new indoor temperature based on thermal model
            thermal_gain = 0.1 * (outdoor_temp[i] - indoor_temp[i-1])
            cooling_effect = 0.2 * cooling_output[i]
            indoor_temp[i] = indoor_temp[i-1] + thermal_gain - cooling_effect
            
            # Other sensor values
            compressor_suction_pressure[i] = 3.0 + 0.1 * cooling_output[i] / self.params['cooling_capacity']
            compressor_discharge_pressure[i] = 15.0 + 0.5 * cooling_output[i] / self.params['cooling_capacity']
            supply_air_temp[i] = indoor_temp[i] - (5.0 * cooling_output[i] / self.params['cooling_capacity'])
            return_air_temp[i] = indoor_temp[i] + 0.5
            airflow_rate[i] = 1000.0 if cooling_needed else 200.0
        
        # Create dataframe
        data = {
            'timestamp': self.timestamps,
            'outdoor_temp': outdoor_temp,
            'indoor_temp': indoor_temp,
            'compressor_power': compressor_power,
            'cooling_output': cooling_output,
            'suction_pressure': compressor_suction_pressure,
            'discharge_pressure': compressor_discharge_pressure,
            'supply_air_temp': supply_air_temp,
            'return_air_temp': return_air_temp,
            'airflow_rate': airflow_rate
        }
        
        return pd.DataFrame(data)
    
    def _apply_faults(self, df):
        """Apply configured faults to the simulation data"""
        # Clone the dataframe to avoid modifying the original
        result = df.copy()
        
        # Apply each fault
        for fault in self.faults:
            # Find indices where the fault is active
            fault_indices = [i for i, t in enumerate(self.timestamps) 
                            if fault['start_time'] <= t and 
                            (fault['end_time'] is None or t <= fault['end_time'])]
            
            if not fault_indices:
                continue
                
            # Calculate fault intensity at each timestep
            fault_intensity = np.zeros(len(self.timestamps))
            
            for idx in fault_indices:
                t = self.timestamps[idx]
                elapsed = (t - fault['start_time']).total_seconds()
                
                if fault['onset_pattern'] == 'step':
                    intensity = fault['severity']
                elif fault['onset_pattern'] == 'linear':
                    max_elapsed = ((fault['end_time'] or self.timestamps[-1]) - 
                                  fault['start_time']).total_seconds()
                    intensity = min(1.0, elapsed / max_elapsed) * fault['severity']
                elif fault['onset_pattern'] == 'exponential':
                    time_constant = 24 * 3600  # 1 day in seconds
                    intensity = (1 - np.exp(-elapsed / time_constant)) * fault['severity']
                elif fault['onset_pattern'] == 'random_walk':
                    np.random.seed(self.seed + hash(fault['type']) % 1000)
                    walk = np.cumsum(np.random.normal(0, 0.1, len(fault_indices)))
                    # Normalize to range [0, severity]
                    walk = (walk - np.min(walk)) / (np.max(walk) - np.min(walk)) * fault['severity']
                    intensity = walk.tolist()
                elif fault['onset_pattern'] == 'sinusoidal':
                    total_duration = ((fault['end_time'] or self.timestamps[-1]) - 
                                     fault['start_time']).total_seconds()
                    # Sinusoidal pattern with increasing amplitude
                    progress = elapsed / total_duration
                    intensity = fault['severity'] * progress * (0.5 + 0.5 * np.sin(progress * 10))
                else:
                    intensity = fault['severity']
                
                fault_intensity[idx] = intensity
            
            # The key fix: Extract only the intensity values for the fault indices
            fault_intensity_subset = fault_intensity[fault_indices]
            
            # Apply fault effects based on type
            if fault['type'] == 'refrigerant_leak':
                # Reduced cooling capacity
                cooling_factor = 1.0 - 0.5 * fault_intensity_subset
                result.loc[fault_indices, 'cooling_output'] *= cooling_factor
                
                # Reduced suction pressure
                result.loc[fault_indices, 'suction_pressure'] *= (1.0 - 0.3 * fault_intensity_subset)
                
                # Increased power consumption (working harder)
                result.loc[fault_indices, 'compressor_power'] *= (1.0 + 0.2 * fault_intensity_subset)
                
                # Higher supply air temperature (less cooling)
                temp_increase = 3.0 * fault_intensity_subset
                result.loc[fault_indices, 'supply_air_temp'] += temp_increase
            
            elif fault['type'] == 'compressor_failure':
                # Reduced power consumption
                result.loc[fault_indices, 'compressor_power'] *= (1.0 - 0.7 * fault_intensity_subset)
                
                # Reduced cooling output
                result.loc[fault_indices, 'cooling_output'] *= (1.0 - 0.9 * fault_intensity_subset)
                
                # Pressure changes
                result.loc[fault_indices, 'suction_pressure'] *= (1.0 + 0.2 * fault_intensity_subset)
                result.loc[fault_indices, 'discharge_pressure'] *= (1.0 - 0.5 * fault_intensity_subset)
            
            elif fault['type'] == 'blocked_filter':
                # Reduced airflow
                result.loc[fault_indices, 'airflow_rate'] *= (1.0 - 0.4 * fault_intensity_subset)
                
                # Increased temperature differential
                temp_diff = 2.0 * fault_intensity_subset
                result.loc[fault_indices, 'return_air_temp'] += temp_diff
                
                # Increased power consumption (fan working harder)
                result.loc[fault_indices, 'compressor_power'] *= (1.0 + 0.15 * fault_intensity_subset)
            
            # Add more fault types as needed
        
        return result
    
    def _apply_sensor_drift(self, df):
        """Apply configured sensor drift to the simulation data"""
        result = df.copy()
        
        for drift in self.drifts:
            # Find indices where drift is active
            drift_indices = [i for i, t in enumerate(self.timestamps) 
                            if drift['start_time'] <= t and 
                            (drift['end_time'] is None or t <= drift['end_time'])]
            
            if not drift_indices:
                continue
            
            # Get the affected sensor column
            sensor_id = drift['sensor_id']
            if sensor_id not in result.columns:
                continue
            
            # Calculate drift magnitude at each timestep
            if drift['type'] == 'linear':
                # Linear drift from 0 to maximum magnitude
                total_duration = ((drift['end_time'] or self.timestamps[-1]) - 
                                 drift['start_time']).total_seconds()
                
                drift_values = np.zeros(len(drift_indices))
                for i, idx in enumerate(drift_indices):
                    t = self.timestamps[idx]
                    elapsed = (t - drift['start_time']).total_seconds()
                    drift_factor = (elapsed / total_duration) * drift['magnitude']
                    drift_values[i] = drift_factor
                
                result.loc[drift_indices, sensor_id] += drift_values
            
            elif drift['type'] == 'step':
                # Sudden step change
                result.loc[drift_indices, sensor_id] += drift['magnitude']
            
            elif drift['type'] == 'random_walk':
                # Random walk drift
                np.random.seed(self.seed + hash(sensor_id) % 1000)
                walk = np.cumsum(np.random.normal(0, 0.1, len(drift_indices)))
                walk = walk / np.max(np.abs(walk)) * drift['magnitude']
                
                result.loc[drift_indices, sensor_id] += walk
            
            elif drift['type'] == 'exponential':
                for idx in drift_indices:
                    t = self.timestamps[idx]
                    elapsed = (t - drift['start_time']).total_seconds()
                    total_duration = ((drift['end_time'] or self.timestamps[-1]) - 
                                     drift['start_time']).total_seconds()
                    # Exponential growth: 1 - e^(-5x) where x goes from 0 to 1
                    progress = elapsed / total_duration
                    magnitude = drift['magnitude'] * (1 - np.exp(-5 * progress))
                    result.loc[idx, sensor_id] += magnitude
            
            elif drift['type'] == 'sinusoidal':
                for i, idx in enumerate(drift_indices):
                    t = self.timestamps[idx]
                    elapsed = (t - drift['start_time']).total_seconds()
                    total_duration = ((drift['end_time'] or self.timestamps[-1]) - 
                                     drift['start_time']).total_seconds()
                    # Sinusoidal pattern with increasing amplitude
                    progress = elapsed / total_duration
                    magnitude = drift['magnitude'] * progress * (0.5 + 0.5 * np.sin(progress * 10))
                    result.loc[idx, sensor_id] += magnitude
        
        return result
    
    def _add_sensor_noise(self, df):
        """Add random noise to sensor readings"""
        result = df.copy()
        
        # Add noise to temperature sensors
        for col in ['outdoor_temp', 'indoor_temp', 'supply_air_temp', 'return_air_temp']:
            if col in result.columns:
                noise = np.random.normal(0, self.sensor_noise['temp_sensor'], len(result))
                result[col] += noise
        
        # Add noise to pressure sensors
        for col in ['suction_pressure', 'discharge_pressure']:
            if col in result.columns:
                noise = np.random.normal(0, self.sensor_noise['pressure_sensor'], len(result))
                result[col] += noise
        
        # Add noise to power sensor
        if 'compressor_power' in result.columns:
            noise = np.random.normal(0, self.sensor_noise['power_sensor'], len(result))
            result['compressor_power'] += noise
        
        # Add noise to flow sensor
        if 'airflow_rate' in result.columns:
            noise = np.random.normal(0, self.sensor_noise['flow_sensor'], len(result))
            result['airflow_rate'] += noise
        
        return result
    
    def simulate(self):
        """Run the full simulation with faults and sensor issues"""
        # Generate normal operation data
        normal_data = self._simulate_normal_operation()
        
        # Apply faults
        data_with_faults = self._apply_faults(normal_data)
        
        # Apply sensor drift
        data_with_drift = self._apply_sensor_drift(data_with_faults)
        
        # Add sensor noise
        final_data = self._add_sensor_noise(data_with_drift)
        
        # Store the result
        self.sensor_data = final_data
        
        # Generate ground truth labels
        self._generate_ground_truth()
        
        return self.sensor_data
    
    def _generate_ground_truth(self):
        """Generate ground truth labels for evaluation"""
        # Create a dataframe to store fault ground truth
        fault_truth = pd.DataFrame({
            'timestamp': self.timestamps,
            'has_fault': False
        })
        
        # Define all possible fault types in the system
        all_fault_types = ['refrigerant_leak', 'compressor_failure', 'blocked_filter',]
        
        # Initialize columns for each fault type
        for fault_type in all_fault_types:
            fault_truth[f'{fault_type}_active'] = False
            fault_truth[f'{fault_type}_severity'] = 0.0
        
        # Mark timestamps with active faults
        for fault in self.faults:
            fault_indices = [i for i, t in enumerate(self.timestamps) 
                            if fault['start_time'] <= t and 
                            (fault['end_time'] is None or t <= fault['end_time'])]
            
            if not fault_indices:
                continue
            
            # Mark that there is a fault
            fault_truth.loc[fault_indices, 'has_fault'] = True
            
            # Mark specific fault type as active
            fault_truth.loc[fault_indices, f'{fault["type"]}_active'] = True
            
            # Calculate severity at each timestep
            for idx in fault_indices:
                t = self.timestamps[idx]
                elapsed = (t - fault['start_time']).total_seconds()
                
                if fault['onset_pattern'] == 'step':
                    intensity = fault['severity']
                elif fault['onset_pattern'] == 'linear':
                    max_elapsed = ((fault['end_time'] or self.timestamps[-1]) - 
                                  fault['start_time']).total_seconds()
                    intensity = min(1.0, elapsed / max_elapsed) * fault['severity']
                elif fault['onset_pattern'] == 'exponential':
                    time_constant = 24 * 3600  # 1 day in seconds
                    intensity = (1 - np.exp(-elapsed / time_constant)) * fault['severity']
                elif fault['onset_pattern'] == 'random_walk':
                    np.random.seed(self.seed + hash(fault['type']) % 1000)
                    walk = np.cumsum(np.random.normal(0, 0.1, len(fault_indices)))
                    # Normalize to range [0, severity]
                    walk = (walk - np.min(walk)) / (np.max(walk) - np.min(walk)) * fault['severity']
                    intensity = walk.tolist()
                elif fault['onset_pattern'] == 'sinusoidal':
                    total_duration = ((fault['end_time'] or self.timestamps[-1]) - 
                                     fault['start_time']).total_seconds()
                    # Sinusoidal pattern with increasing amplitude
                    progress = elapsed / total_duration
                    intensity = fault['severity'] * progress * (0.5 + 0.5 * np.sin(progress * 10))
                else:
                    intensity = fault['severity']
                
                fault_truth.loc[idx, f'{fault["type"]}_severity'] = intensity
        
        # Create a dataframe to store drift ground truth
        drift_truth = pd.DataFrame({
            'timestamp': self.timestamps
        })
        
        # Define all possible sensors in the system
        all_sensors = [
            'outdoor_temp', 'indoor_temp', 'supply_air_temp', 'return_air_temp',
            'suction_pressure', 'discharge_pressure', 'compressor_power', 'airflow_rate',
            'cooling_output'
        ]
        
        # Add columns for all sensors' drift status
        for sensor_id in all_sensors:
            drift_truth[f'{sensor_id}_has_drift'] = False
            drift_truth[f'{sensor_id}_drift_type'] = None
            drift_truth[f'{sensor_id}_drift_magnitude'] = 0.0
        
        # Mark timestamps with active drift
        for drift in self.drifts:
            sensor_id = drift['sensor_id']
            drift_indices = [i for i, t in enumerate(self.timestamps) 
                            if drift['start_time'] <= t and 
                            (drift['end_time'] is None or t <= drift['end_time'])]
            
            drift_truth.loc[drift_indices, f'{sensor_id}_has_drift'] = True
            drift_truth.loc[drift_indices, f'{sensor_id}_drift_type'] = drift['type']
            
            # Calculate magnitude at each timestep
            if drift['type'] == 'linear':
                total_duration = ((drift['end_time'] or self.timestamps[-1]) - 
                                 drift['start_time']).total_seconds()
                
                for idx in drift_indices:
                    t = self.timestamps[idx]
                    elapsed = (t - drift['start_time']).total_seconds()
                    magnitude = (elapsed / total_duration) * drift['magnitude']
                    drift_truth.loc[idx, f'{sensor_id}_drift_magnitude'] = magnitude
            
            elif drift['type'] == 'step':
                drift_truth.loc[drift_indices, f'{sensor_id}_drift_magnitude'] = drift['magnitude']
            
            elif drift['type'] == 'random_walk':
                np.random.seed(self.seed + hash(sensor_id) % 1000)
                walk = np.cumsum(np.random.normal(0, 0.1, len(drift_indices)))
                walk = walk / np.max(np.abs(walk)) * drift['magnitude']
                
                for i, idx in enumerate(drift_indices):
                    drift_truth.loc[idx, f'{sensor_id}_drift_magnitude'] = walk[i]
            
            elif drift['type'] == 'exponential':
                for idx in drift_indices:
                    t = self.timestamps[idx]
                    elapsed = (t - drift['start_time']).total_seconds()
                    total_duration = ((drift['end_time'] or self.timestamps[-1]) - 
                                     drift['start_time']).total_seconds()
                    # Exponential growth: 1 - e^(-5x) where x goes from 0 to 1
                    progress = elapsed / total_duration
                    magnitude = drift['magnitude'] * (1 - np.exp(-5 * progress))
                    drift_truth.loc[idx, f'{sensor_id}_drift_magnitude'] = magnitude
            
            elif drift['type'] == 'sinusoidal':
                for i, idx in enumerate(drift_indices):
                    t = self.timestamps[idx]
                    elapsed = (t - drift['start_time']).total_seconds()
                    total_duration = ((drift['end_time'] or self.timestamps[-1]) - 
                                     drift['start_time']).total_seconds()
                    # Sinusoidal pattern with increasing amplitude
                    progress = elapsed / total_duration
                    magnitude = drift['magnitude'] * progress * (0.5 + 0.5 * np.sin(progress * 10))
                    drift_truth.loc[idx, f'{sensor_id}_drift_magnitude'] = magnitude
        
        # Store ground truth
        self.fault_truth = fault_truth
        self.drift_truth = drift_truth
    
    def generate_natural_language_summary(self, window_size=12):
        """
        Generate natural language summaries of the data
        
        Parameters:
        -----------
        window_size: int
            Number of readings to summarize (e.g., 12 readings = 1 hour with 5-min intervals)
        """
        if self.sensor_data is None:
            raise ValueError("Must run simulation before generating summaries")
        
        summaries = []
        
        # Process data in windows
        for i in range(0, len(self.sensor_data), window_size):
            window = self.sensor_data.iloc[i:i+window_size]
            
            if len(window) == 0:
                continue
            
            start_time = window['timestamp'].iloc[0]
            end_time = window['timestamp'].iloc[-1]
            
            # Basic summary template
            summary = f"System status report from {start_time} to {end_time}:\n"
            
            # Temperature summary
            indoor_temp = window['indoor_temp']
            summary += f"- Indoor temperature averaged {indoor_temp.mean():.1f}°C "
            summary += f"(range: {indoor_temp.min():.1f}°C to {indoor_temp.max():.1f}°C).\n"
            
            # Compressor operation
            power = window['compressor_power']
            if power.mean() > 0.1 * self.params['nominal_power']:
                runtime_pct = 100 * (power > 0.2 * self.params['nominal_power']).mean()
                summary += f"- Compressor ran approximately {runtime_pct:.0f}% of the time "
                summary += f"with average power draw of {power.mean():.2f} kW.\n"
            else:
                summary += "- Compressor was mostly inactive during this period.\n"
            
            # Pressure readings
            suction = window['suction_pressure']
            discharge = window['discharge_pressure']
            summary += f"- Pressure readings: suction {suction.mean():.2f} bar, "
            summary += f"discharge {discharge.mean():.2f} bar.\n"
            
            # Airflow
            airflow = window['airflow_rate']
            summary += f"- Average airflow rate was {airflow.mean():.0f} L/s.\n"
            
            # Check for anomalies
            anomalies = []
            
            # Temperature differential check
            temp_diff = window['return_air_temp'] - window['supply_air_temp']
            if temp_diff.mean() > 8.0:
                anomalies.append("Unusually high temperature differential between supply and return air")
            elif temp_diff.mean() < 2.0 and power.mean() > 0.5 * self.params['nominal_power']:
                anomalies.append("Low temperature differential despite active cooling")
            
            # Pressure ratio check
            pressure_ratio = window['discharge_pressure'] / window['suction_pressure']
            if pressure_ratio.mean() > 6.0:
                anomalies.append("High compression ratio detected")
            elif pressure_ratio.mean() < 3.0 and power.mean() > 0.5 * self.params['nominal_power']:
                anomalies.append("Low compression ratio during active cooling")
            
            # Add anomalies to summary
            if anomalies:
                summary += "\nPotential issues detected:\n"
                for anomaly in anomalies:
                    summary += f"- {anomaly}\n"
            else:
                summary += "\nNo significant anomalies detected in this time period based on hardcoded rules.\n"
            
            summaries.append({
                'start_time': start_time,
                'end_time': end_time,
                'summary': summary
            })
        
        return pd.DataFrame(summaries)
    
    def save_data(self, base_filename=None, generate_summary=False):
        """Save simulation data and ground truth to CSV files"""
        if self.sensor_data is None:
            raise ValueError("Must run simulation before saving data")
        
        # Use configured output prefix if no filename provided
        if base_filename is None:
            base_filename = self.output_prefix
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(base_filename) if os.path.dirname(base_filename) else '.', exist_ok=True)
        
        self.sensor_data.to_csv(f"{base_filename}_sensor_data.csv", index=False)
        self.fault_truth.to_csv(f"{base_filename}_fault_truth.csv", index=False)
        self.drift_truth.to_csv(f"{base_filename}_drift_truth.csv", index=False)
        
        # Also save natural language summaries if requested
        output_files = {
            'sensor_data': f"{base_filename}_sensor_data.csv",
            'fault_truth': f"{base_filename}_fault_truth.csv",
            'drift_truth': f"{base_filename}_drift_truth.csv",
            'config': f"{base_filename}_config.yaml"
        }
        
        if generate_summary:
            summaries = self.generate_natural_language_summary()
            summaries.to_csv(f"{base_filename}_nl_summaries.csv", index=False)
            output_files['nl_summaries'] = f"{base_filename}_nl_summaries.csv"
        
        # Save the configuration used
        with open(f"{base_filename}_config.yaml", 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        return output_files 