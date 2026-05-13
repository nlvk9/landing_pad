# Laser Motion Classifier

A PyTorch-based motion classification system for laser dot tracking data streamed from an ESP32-CAM + VL53L0X sensor.

## Classes
| Label | Meaning |
|-------|---------|
| `STABLE` | Laser barely moves |
| `SWEEP` | Smooth left-right motion |
| `DRIFT` | Slow directional shift over time |
| `JITTER` | Random/noisy movement or tracking instability |

## Project Structure
```
laser_motion_classifier/
├── collect.py          # Live data collection from ESP32
├── autolabel.py        # Rule-based auto-labeling
├── label_tool.py       # Interactive manual labeling tool
├── dataset.py          # Dataset builder (sliding windows)
├── model.py            # GRU model definition
├── train.py            # Training script
├── evaluate.py         # Evaluation + confusion matrix
├── infer.py            # Real-time inference from ESP32 or CSV
├── config.py           # All hyperparameters and paths
├── utils.py            # Shared utilities
├── requirements.txt
└── data/
    ├── raw/            # Raw CSV logs from collect.py
    ├── labeled/        # CSVs with 'label' column added
    └── processed/      # Windowed .npz files for training
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Collect data from ESP32
```bash
# Set your ESP32 IP in config.py first
python collect.py --duration 60 --output data/raw/session_01.csv
```

### 3. Label data
```bash
# Option A: Rule-based auto-labeling (fast, good for bootstrapping)
python autolabel.py --input data/raw/session_01.csv --output data/labeled/session_01.csv

# Option B: Interactive manual labeling tool
python label_tool.py --input data/raw/session_01.csv --output data/labeled/session_01.csv
```

### 4. Build dataset
```bash
python dataset.py --input-dir data/labeled --output-dir data/processed
```

### 5. Train
```bash
python train.py
```

### 6. Evaluate
```bash
python evaluate.py --checkpoint checkpoints/best_model.pt
```

### 7. Real-time inference
```bash
# From live ESP32 stream
python infer.py --source esp32

# From a CSV file (for testing/replay)
python infer.py --source csv --file data/raw/session_01.csv
```
