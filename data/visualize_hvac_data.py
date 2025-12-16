import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path

def load_data(base_filename):
    """Load simulation data and ground truth from CSV files"""
    sensor_data = pd.read_csv(f"{base_filename}_sensor_data.csv")
    fault_truth = pd.read_csv(f"{base_filename}_fault_truth.csv")
    drift_truth = pd.read_csv(f"{base_filename}_drift_truth.csv")
    
    # Convert timestamp columns to datetime
    for df in [sensor_data, fault_truth, drift_truth]:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    return sensor_data, fault_truth, drift_truth

def visualize_sensor_data(sensor_data, fault_truth, drift_truth, output_file=None):
    """Visualize sensor data with fault and drift annotations"""
    # Define sensor name mapping for better legend labels
    sensor_name_mapping = {
        'outdoor_temp': 'Outdoor Temperature',
        'indoor_temp': 'Indoor Temperature', 
        'supply_air_temp': 'Supply Air Temperature',
        'return_air_temp': 'Return Air Temperature',
        'suction_pressure': 'Suction Pressure',
        'discharge_pressure': 'Discharge Pressure',
        'compressor_power': 'Compressor Power',
        'cooling_output': 'Cooling Output',
        'airflow_rate': 'Airflow Rate'
    }
    
    # Define sensor groups for plotting
    sensor_groups = [
        {
            'title': 'Temperature Sensors',
            'sensors': ['outdoor_temp', 'indoor_temp', 'supply_air_temp', 'return_air_temp'],
            'ylabel': 'Temperature (°C)'
        },
        {
            'title': 'Pressure Sensors',
            'sensors': ['suction_pressure', 'discharge_pressure'],
            'ylabel': 'Pressure (bar)'
        },
        {
            'title': 'Power and Cooling',
            'sensors': ['compressor_power', 'cooling_output'],
            'ylabel': 'Power/Cooling (kW)'
        },
        {
            'title': 'Airflow',
            'sensors': ['airflow_rate'],
            'ylabel': 'Airflow (L/s)'
        }
    ]
    
    # Create a color map for all sensors to ensure unique colors
    all_sensors_in_groups = [sensor for group in sensor_groups for sensor in group['sensors']]
    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']
    color_map = {sensor: colors[i % len(colors)] for i, sensor in enumerate(all_sensors_in_groups)}

    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharex=True)
    axes_flat = axes.flatten()
    
    # Convert timestamps to hours (assuming hourly data)
    start_time = sensor_data['timestamp'].min()
    hours = [(t - start_time).total_seconds() / 3600 for t in sensor_data['timestamp']]
    
    # Collect all legend handles and labels
    all_handles = []
    all_labels = []
    
    # Plot each sensor group
    for i, group in enumerate(sensor_groups):
        ax = axes_flat[i]
        
        # Plot each sensor in the group
        for sensor in group['sensors']:
            # Use proper display name for legend
            display_name = sensor_name_mapping.get(sensor, sensor)
            line, = ax.plot(hours, sensor_data[sensor], label=display_name, color=color_map.get(sensor))
            all_handles.append(line)
            all_labels.append(display_name)
        
        # Set title and labels
        ax.set_title(group['title'], fontsize=18)
        ax.set_ylabel(group['ylabel'], fontsize=18)
        ax.grid(True, alpha=0.3)
        
        # Set y-axis limits to be more representative
        group_data = []
        for sensor in group['sensors']:
            if sensor in sensor_data.columns:
                group_data.extend(sensor_data[sensor].values)
        
        if group_data:
            data_min, data_max = min(group_data), max(group_data)
            data_range = data_max - data_min
            
            # Add some padding to the range (10% on each side)
            padding = data_range * 0.1
            y_min = data_min - padding
            y_max = data_max + padding
            
            # Ensure we don't go below 0 for physical quantities
            if 'temp' in group['title'].lower() or 'pressure' in group['title'].lower() or 'power' in group['title'].lower() or 'cooling' in group['title'].lower() or 'airflow' in group['title'].lower():
                y_min = max(0, y_min)
            
            ax.set_ylim(y_min, y_max)
        
        # Format y-axis ticks
        ax.tick_params(axis='y', labelsize=18)
    
    # Format x-axis for all subplots
    for ax in axes_flat:
        ax.set_xticks(range(0, int(max(hours)) + 24, 24))

    # Set x-tick labels only for the bottom plots
    for ax in axes[1, :]:
        ax.set_xticklabels([f"{h}" for h in range(0, int(max(hours)) + 24, 24)], fontsize=18)
    
    # Set common x-label for the figure
    fig.supxlabel('Hours (24-hour increments)', fontsize=18)
    
    # Create a single legend at the bottom of the figure
    fig.legend(all_handles, all_labels, loc='lower center', bbox_to_anchor=(0.5, 0.05), 
              ncol=5, fontsize=18, frameon=True)
    
    # Adjust layout to make room for the legend and x-label
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)
    
    # Save or show the figure
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_file}")
    else:
        plt.show()

def visualize_fault_severity(fault_truth, output_file=None):
    """Visualize fault severity over time"""
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Get fault severity columns (ending with _severity)
    severity_cols = [col for col in fault_truth.columns if col.endswith('_severity')]
    
    # Convert timestamps to hours
    start_time = fault_truth['timestamp'].min()
    hours = [(t - start_time).total_seconds() / 3600 for t in fault_truth['timestamp']]
    
    # Plot each fault type's severity
    if severity_cols:
        for severity_col in severity_cols:
            fault_type = severity_col.replace('_severity', '').replace('_', ' ').title()
            ax.plot(hours, fault_truth[severity_col], 
                    label=f"{fault_type}")
    else:
        # If no faults, just show a flat zero line
        ax.plot(hours, np.zeros(len(hours)), 
                label="No faults")
    
    # Set title and labels
    ax.set_xlabel('Hours (24-hour increments)', fontsize=18)
    ax.set_ylabel('Severity', fontsize=18)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=18)
    
    # Format x-axis to show hours in 24-hour increments
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    
    # Save or show the figure
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Fault severity visualization saved to {output_file}")
    else:
        plt.show()

def visualize_drift_magnitude(drift_truth, output_file=None):
    """Visualize sensor drift magnitude over time"""
    # Find columns with drift information
    drift_cols = [col for col in drift_truth.columns if col.endswith('_has_drift')]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Convert timestamps to hours
    start_time = drift_truth['timestamp'].min()
    hours = [(t - start_time).total_seconds() / 3600 for t in drift_truth['timestamp']]
    
    # Plot each sensor's drift
    if drift_cols:
        for drift_col in drift_cols:
            sensor_id = drift_col.replace('_has_drift', '')
            magnitude_col = f"{sensor_id}_drift_magnitude"
            
            if magnitude_col in drift_truth.columns:
                # Create a full timeline series with zeros for no drift
                full_magnitude = pd.Series(0.0, index=range(len(drift_truth)))
                
                # Fill in actual magnitude values where drift exists
                drift_indices = drift_truth[drift_col] == True
                if any(drift_indices):
                    full_magnitude[drift_indices] = drift_truth.loc[drift_indices, magnitude_col].values
                
                ax.plot(hours, full_magnitude, 
                        label=f"{sensor_id.replace('_', ' ').title()} Drift")
    else:
        # If no drifts, just show a flat zero line
        ax.plot(hours, np.zeros(len(hours)), 
                label="No sensor drift")
    
    # Set title and labels
    ax.set_xlabel('Hours (24-hour increments)', fontsize=18)
    ax.set_ylabel('Drift Magnitude', fontsize=18)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=18)
    
    # Format x-axis to show hours in 24-hour increments
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    
    # Save or show the figure
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Drift magnitude visualization saved to {output_file}")
    else:
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Visualize HVAC simulation data')
    parser.add_argument('base_filename', help='Base filename for the simulation data (without _sensor_data.csv)')
    parser.add_argument('--output', '-o', help='Output file for the visualization (e.g., output.png)')
    parser.add_argument('--fault-plot', action='store_true', help='Generate separate fault severity plot')
    parser.add_argument('--drift-plot', action='store_true', help='Generate separate drift magnitude plot')
    
    args = parser.parse_args()
    
    # Load data
    sensor_data, fault_truth, drift_truth = load_data(args.base_filename)
    
    # Create output directory if it doesn't exist
    if args.output:
        output_dir = Path(args.output).parent
        if output_dir and not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)
    
    # Visualize sensor data
    output_file = args.output if args.output else None
    visualize_sensor_data(sensor_data, fault_truth, drift_truth, output_file)
    
    # Generate additional plots if requested
    if args.fault_plot:
        fault_output = None
        if args.output:
            fault_output = str(Path(args.output).with_name(f"{Path(args.output).stem}_fault{Path(args.output).suffix}"))
        visualize_fault_severity(fault_truth, fault_output)
    
    if args.drift_plot:
        drift_output = None
        if args.output:
            drift_output = str(Path(args.output).with_name(f"{Path(args.output).stem}_drift{Path(args.output).suffix}"))
        visualize_drift_magnitude(drift_truth, drift_output)

if __name__ == "__main__":
    main() 