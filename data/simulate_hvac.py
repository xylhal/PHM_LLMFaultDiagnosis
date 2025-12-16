import os
import yaml
import glob
import argparse
from pathlib import Path
from hvac_simulator import HVACSimulation

def generate_dataset(config_file, output_dir='datasets', viz_dir=None, visualize=False, display_summary=False, generate_summary=False):
    """
    Generate a dataset from a configuration file
    
    Parameters:
    -----------
    config_file: str
        Path to the YAML configuration file
    output_dir: str
        Directory to save the data files
    viz_dir: str or None
        Directory to save visualization files (if None, uses output_dir)
    visualize: bool
        Whether to generate visualizations
    display_summary: bool
        Whether to display a sample summary
    generate_summary: bool
        Whether to generate natural language summaries
    
    Returns:
    --------
    dict
        Paths to the generated files
    """
    # Load configuration
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get output prefix from config or filename
    output_prefix = config.get('simulation', {}).get('output_prefix')
    if not output_prefix:
        output_prefix = os.path.splitext(os.path.basename(config_file))[0]
    
    # Set full output path
    output_path = os.path.join(output_dir, output_prefix)
    
    # Update config with output path
    if 'simulation' not in config:
        config['simulation'] = {}
    config['simulation']['output_prefix'] = output_path
    
    # Create simulation
    sim = HVACSimulation(config=config)
    
    # Run simulation
    print(f"Generating dataset from {config_file}...")
    data = sim.simulate()
    
    # Save data
    output_files = sim.save_data(generate_summary=generate_summary)
    
    print(f"Generated {len(data)} data points")
    print(f"Files saved to:")
    for key, path in output_files.items():
        print(f"  - {key}: {path}")
    
    # Generate natural language summaries
    if generate_summary:
        summaries = sim.generate_natural_language_summary()
        
        # Display a sample summary if requested
        if display_summary:
            print(f"\nGenerated {len(summaries)} natural language summaries")
            print("\nSample natural language summary:")
            if len(summaries) > 5:
                print(summaries['summary'].iloc[5])
            else:
                print(summaries['summary'].iloc[0])
    
    # Generate visualizations if requested
    if visualize:
        try:
            from visualize_hvac_data import visualize_sensor_data, visualize_fault_severity, visualize_drift_magnitude
            import matplotlib.pyplot as plt
            
            # Use visualization directory if specified, otherwise use data directory
            viz_path = os.path.join(viz_dir or output_dir, output_prefix)
            
            # Create visualization directory if it doesn't exist
            os.makedirs(os.path.dirname(viz_path) if os.path.dirname(viz_path) else '.', exist_ok=True)
            
            print("\nGenerating visualizations...")
            
            # Main sensor visualization
            viz_file = f"{viz_path}_visualization.png"
            visualize_sensor_data(sim.sensor_data, sim.fault_truth, sim.drift_truth, viz_file)
            output_files['visualization'] = viz_file
            
            # Fault severity visualization
            fault_viz_file = f"{viz_path}_fault.png"
            visualize_fault_severity(sim.fault_truth, fault_viz_file)
            output_files['fault_visualization'] = fault_viz_file
            
            # Drift magnitude visualization
            drift_viz_file = f"{viz_path}_drift.png"
            visualize_drift_magnitude(sim.drift_truth, drift_viz_file)
            output_files['drift_visualization'] = drift_viz_file
            
            print("Visualizations saved.")
        except ImportError as e:
            print(f"Visualization module not available. Skipping visualization. Error: {e}")
    
    return output_files

def main():
    parser = argparse.ArgumentParser(description='Generate HVAC simulation datasets')
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--config', '-c', help='Single config file to use')
    input_group.add_argument('--config-dir', '-d', help='Directory containing multiple config files')
    
    # Output options
    parser.add_argument('--output-dir', default='data/datasets', help='Output directory for data files')
    parser.add_argument('--viz-dir', default='data/visualizations', help='Output directory for visualization files (defaults to output-dir if not specified)')
    
    # Visualization and display options
    parser.add_argument('--visualize', '-v', action='store_true', help='Generate visualizations')
    parser.add_argument('--summary', '-s', action='store_true', help='Display sample summary')
    parser.add_argument('--nl-summary', action='store_true', help='Generate natural language summaries')
    
    # Filter options for directory mode
    parser.add_argument('--pattern', '-p', default='*.yaml', help='File pattern to match in config directory')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create visualization directory if specified
    if args.viz_dir and args.visualize:
        os.makedirs(args.viz_dir, exist_ok=True)
    
    if args.config:
        # Generate single dataset
        generate_dataset(
            args.config, 
            args.output_dir,
            args.viz_dir,
            visualize=args.visualize,
            display_summary=args.summary,
            generate_summary=args.nl_summary
        )
    
    elif args.config_dir:
        # Generate multiple datasets
        config_files = glob.glob(os.path.join(args.config_dir, args.pattern))
        
        if not config_files:
            print(f"No config files found in {args.config_dir} matching pattern {args.pattern}")
            return
        
        print(f"Found {len(config_files)} configuration files")
        
        for i, config_file in enumerate(config_files):
            print(f"\nProcessing file {i+1}/{len(config_files)}: {config_file}")
            generate_dataset(
                config_file, 
                args.output_dir,
                args.viz_dir,
                visualize=args.visualize,
                display_summary=args.summary,
                generate_summary=args.nl_summary
            )
        
        print(f"\nCompleted generation of {len(config_files)} datasets")

if __name__ == "__main__":
    main() 