# PHMAgent

## Overview
This repository contains code to reproduce the work in:
**“Exploring LLM-based Agentic Frameworks for Fault Diagnosis”** — X. Y. Lee, L. Vidyaratne, A. Farahat, C. Gupta, *Annual Conference of the PHM Society (2025)*.  
Paper: [PHM Society proceedings page](https://papers.phmsociety.org/index.php/phmconf/article/view/4350)

This repo contains:
- An HVAC simulator to generate synthetic sensor datasets with faults/drift (`data/`)
- An LLM-based monitoring agent to detect anomalies and (optionally) classify faults (`multi_tool_agent/`)
- Saved outputs (JSON + plots) under `results/`

## Setup
- Create the conda environment:
`conda env create -f environment.yml && conda activate phmagent`
- Set your OpenAI API key:
`export OPENAI_API_KEY='...'`

Notes:
- `multi_tool_agent/anomaly_agent_monitor.py` and `multi_tool_agent/multi_agent_monitor.py` read the key from `OPENAI_API_KEY`


## Project Structure
- `data/`
  - `configs/`: YAML configuration files for different simulation scenarios
  - `datasets/`: Generated datasets + ground truth CSVs
  - `visualizations/`: Generated plots from simulated sensor data
  - `hvac_simulator.py`: HVAC simulation environment
  - `simulate_hvac.py`: Dataset generator (can optionally create plots + natural language summaries)
  - `visualize_hvac_data.py`: Visualization utilities (imported by `simulate_hvac.py`)
- `multi_tool_agent/`: LLM/agent monitoring system
  - `anomaly_agent_monitor.py`: Main entry point (anomaly detection + single agent fault classification)
  - `hvac_base.py`: Dataset loader + shared utilities
  - `multi_agent_monitor.py`: Alternative monitoring entry point (anomaly detection + multi agent fault classification)
- `results/`: Output artifacts from monitoring runs 
- `run_exp.sh`: Convenience script with example commands to run `multi_tool_agent/multi_agent_monitor.py` in different input modes (data / stats / summary)
- `environment.yml`: Conda environment definition (Python dependencies) for reproducing environment


## Configuration
Simulation scenarios live in `data/configs/`. Common ones:
- `hv_multi_fault.yaml`
- `hv_single_fault_periodic.yaml`
- `hv_normal_operation.yaml`
- `hv_sensor_drift.yaml`
- `hv_refrigerant_leak.yaml`
- `hv_compressor_failure.yaml`
- `hv_complex_verylong.yaml`
- `hv_config_template.yaml`

### Config schema (high level)
See `data/configs/hv_config_template.yaml` for a commented example. The simulator expects:
- **`simulation`**: `duration_days`, `sampling_interval_minutes`, `seed`, `output_prefix`
- **`system`**: HVAC parameters (ambient temperature, target temperature, capacities, etc.)
- **`sensor_noise`**: per-sensor noise magnitudes
- **`faults`**: list of `{type, start_day, duration_days, severity, onset_pattern}`
- **`drifts`**: list of `{sensor_id, type, magnitude, start_day, duration_days}`

## Usage
To generate a dataset from a single config (writes CSVs to `data/datasets/` and plots to `data/visualizations/`):
- `python data/simulate_hvac.py --config data/configs/hv_multi_fault.yaml -s -v`

To generate datasets for all configs in a directory:
- `python data/simulate_hvac.py --config-dir data/configs -v`
  
### Dataset naming convention
Monitoring scripts load datasets from `data/datasets/` using the prefix **`<dataset_name>`**:
- `data/datasets/<dataset_name>_sensor_data.csv`
- `data/datasets/<dataset_name>_fault_truth.csv` (if present)
- `data/datasets/<dataset_name>_drift_truth.csv` (if present)
- `data/datasets/<dataset_name>_nl_summaries.csv` (optional; only if you generated natural language summaries)

### Run the monitoring system (examples)
- Run anomaly detection using raw data (default) and include summary statistics in the prompt:
`python multi_tool_agent/anomaly_agent_monitor.py --filename results_0 --dataset multi_fault --use_stats`

- Run anomaly detection + centralized fault classification:
`python multi_tool_agent/anomaly_agent_monitor.py --filename results_1 --dataset multi_fault --centralized_classify_faults --use_stats`

- Run anomaly detection + decentralized fault classification (specialized agents per fault type):
`python multi_tool_agent/anomaly_agent_monitor.py --filename results_2 --dataset multi_fault --decentralized_classify_faults --use_stats`

### Rule-based baseline (non-LLM)
`multi_tool_agent/anomaly_agent_monitor.py` also includes a simple rule-based baseline for comparison:
- **Anomaly detection**: `--rule_based_anomaly` (threshold-based checks calibrated from the normal-operation dataset)
- **Fault classification**: `--rule_based_fault_classification` (simple domain-threshold rules for fault types)

Example:
`python multi_tool_agent/anomaly_agent_monitor.py --filename rb_0 --dataset multi_fault --rule_based_anomaly --rule_based_fault_classification`

### Multi-agent monitoring (parallel drift + per-fault detection)
`multi_tool_agent/multi_agent_monitor.py` supports toggling inputs (raw data / stats / summaries) and a continuous learning mode. Example commands are in `run_exp.sh`.

### Outputs
- **Datasets**: CSVs written under `data/datasets/` and plots under `data/visualizations/` (when `-v/--visualize` is used).
- **Monitoring results**: JSON saved under `results/` (and plots under `results/plots` for some modes).
