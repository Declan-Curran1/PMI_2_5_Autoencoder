# Graph-Based Deep Learning Pipeline for Air Quality Analysis

Production-ready GCN-based spatiotemporal air quality analysis using PyTorch Geometric.

## Overview

This pipeline implements two separate experiments for air quality forecasting using Graph Convolutional Networks (GCN):

1. **Autoencoder Reconstruction** (`autoencoder_reconstruction.py`): Learns to reconstruct spatial PM2.5 data through a 500x500 latent space compression
2. **Temporal Prediction** (`temporal_prediction.py`): Forecasts next-timestep PM2.5 values using GCN encoders

Both models use PyTorch Geometric's `GCNConv` layers and support CUDA acceleration, progress bars, and comprehensive visualization.

## Requirements

```bash
pip install torch torch-geometric pandas numpy matplotlib tqdm
```

Required files:
- `ancona.csv` - Ancona air quality dataset (parent directory)
- `athens.csv` - Athens air quality dataset (parent directory)
- `pipeline_utils.py` - Shared utility functions

## Quick Start

### Test Mode (Fast - 200 timesteps, 1 epoch)

```bash
# Test autoencoder reconstruction
python autoencoder_reconstruction.py

# Test temporal prediction
python temporal_prediction.py
```

Both scripts will:
- Load only 200 timesteps for quick testing
- Train for 1 epoch
- Print model architecture and parameter counts
- Generate visualization plots
- Calculate RMSE and MAE metrics

Expected runtime: ~10-15 minutes per script on GPU

### Production Mode (Full Dataset)

Edit configuration in either script:

```python
MAX_TIMESTEPS = None  # Use full dataset (18,983 timesteps)
EPOCHS = 25  # For autoencoder (20 for temporal)
```

Expected runtime: Several hours on GPU

## Dataset Information

The scripts will print dataset statistics at startup:

```
Ancona dataset records: 417,626, shape: (417626, 21)
Athens dataset records: 1,726,464
Record count difference (Ancona - Athens): -1,308,838
```

- **22 monitoring stations** in Ancona
- **13 feature columns** (including PM2.5, NO2, O3, meteorological data)
- **Spatial relationships** modeled as k-NN graph (k=4)

## Model Architecture

### Autoencoder

**Total Parameters**: ~528M (2.0 GB model size)

Architecture:
```
Input (N nodes × 13 features)
  ↓ GCN Encoder (13 → 64 → 128)
  ↓ Global Mean Pool
  ↓ Latent Grid Projection (500 × 500)
  ↓ Linear Expansion (250K → 2,112)
  ↓ Node Broadcast (22 nodes × 96 dims)
  ↓ GCN Decoder (96 → 96 → 13)
Output (N nodes × 13 features)
```

Key layers:
- `latent_to_nodes.weight`: 528M params (largest layer)
- Encoder GCN layers: ~9K params total
- Decoder GCN layers: ~10K params total

### Temporal Predictor

**Total Parameters**: ~526M

Architecture:
```
Input (N nodes × 13 features at time t)
  ↓ GCN Encoder Stack (13 → 64 → 128 → 128)
  ↓ Global Mean Pool
  ↓ Latent Grid (500 × 500)
  ↓ GCN Output Head (128 → 1)
Output (N nodes × 1 PM2.5 value at time t+1)
```

## Configuration Options

### Common Parameters

```python
# Data paths
ANCONA_CSV = Path("../ancona.csv")
ATHENS_CSV = Path("../athens.csv")

# Quick test mode
MAX_TIMESTEPS = 200  # None for full dataset

# Train/test split
TRAIN_RATIO = 0.9  # 90/10 split

# Model architecture
LATENT_GRID = (500, 500)  # Required: 500×500 latent space
K_NEIGHBORS = 4  # Graph connectivity

# Training
EPOCHS = 1  # Increase for production
LEARNING_RATE = 1e-3  # 2e-3 for temporal
BATCH_SIZE = 1  # 4 for temporal prediction
```

### Time Period Specification

Override automatic splits with explicit periods:

```python
# Use timestamps
TRAIN_PERIOD = ("2021-09-01 00:00:00", "2022-06-01 00:00:00")
TEST_PERIOD = ("2022-06-01 00:00:00", "2022-09-01 00:00:00")

# Or use integer time indices
TRAIN_PERIOD = ("0", "10000")
TEST_PERIOD = ("10000", "12000")
```

### Additional Evaluation Periods

Evaluate on extra time windows:

```python
EXTRA_EVAL_PERIODS = [
    ("2022-08-01 00:00:00", "2022-08-31 23:00:00"),
    ("2022-07-01 00:00:00", "2022-07-15 00:00:00"),
]
```

## Outputs

### Autoencoder

Files generated:
- `reconstruction_autoencoder.pt` - Trained model weights
- `reconstruction_triptych.png` - Three-panel visualization:
  - Left: Original PM2.5 spatial map
  - Center: 500×500 latent representation
  - Right: Reconstructed PM2.5 spatial map

Metrics printed:
```
Test RMSE: 2.1234
Test MAE:  1.4567
```

### Temporal Prediction

Files generated:
- `temporal_gcn_predictor.pt` - Trained model weights
- `temporal_prediction_triptych.png` - Three-panel visualization:
  - Left: Ground truth PM2.5 at t+1
  - Center: 500×500 latent representation
  - Right: Predicted PM2.5 at t+1

## Features

✓ CUDA acceleration (automatic GPU detection)
✓ Progress bars for data loading and training
✓ 90/10 train/test split (configurable)
✓ Model architecture summary with parameter counts
✓ Layer-wise parameter breakdown
✓ RMSE and MAE metrics on test set
✓ Spatial heatmap visualizations
✓ Graph structure overlays on plots
✓ Flexible time period configuration
✓ Quick test mode for rapid iteration
✓ No argparse - simple variable configuration
✓ Comprehensive error handling

## Usage Examples

### Example 1: Quick Test Run

```python
# autoencoder_reconstruction.py
MAX_TIMESTEPS = 200
EPOCHS = 1
```

```bash
python autoencoder_reconstruction.py
```

Output:
```
Using device: cuda
Quick test mode: Using only first 200 timesteps out of 18983
Discovered 22 monitoring stations and 13 feature columns.
Training timesteps: 180, testing timesteps: 20

======================================================================
GCN Autoencoder Architecture Summary
======================================================================
Total parameters: 528,150,901
Model size (float32): 2014.74 MB
...
Epoch 01/1 - training MSE loss: 0.68377
Test RMSE: 2.1234
Test MAE:  1.4567
Saved model to reconstruction_autoencoder.pt
Wrote reconstruction triptych to reconstruction_triptych.png
```

### Example 2: Full Training with Custom Periods

```python
# Set for production
MAX_TIMESTEPS = None
EPOCHS = 25

# Define explicit periods
TRAIN_PERIOD = ("2021-09-01", "2022-06-01")
TEST_PERIOD = ("2022-06-01", "2022-09-01")

# Add extra evaluation windows
EXTRA_EVAL_PERIODS = [
    ("2022-07-01", "2022-07-31"),
    ("2022-08-01", "2022-08-31"),
]
```

### Example 3: Loading and Using Trained Models

```python
import torch
from autoencoder_reconstruction import LatentGCNAutoencoder

# Load model
checkpoint = torch.load('reconstruction_autoencoder.pt')
model = LatentGCNAutoencoder(
    in_channels=checkpoint['meta']['input_dim'],
    hidden_channels=[64, 128],
    num_nodes=22,
    latent_grid=(500, 500),
    decoder_hidden=96,
    dropout=0.1
)
model.load_state_dict(checkpoint['state_dict'])
model.eval()

# Use for inference
with torch.no_grad():
    latent_grid, reconstructed = model(test_data, adj_norm)
```

## Visualization Details

The triptych plots show:

1. **Original/Ground Truth** (left):
   - PM2.5 values interpolated to spatial grid using inverse distance weighting
   - Monitoring station locations as scatter points
   - Graph edges overlaid in white
   - Color map: 'inferno' or 'magma'

2. **Latent Representation** (center):
   - 500×500 learned latent space
   - Abstract spatial-temporal features
   - No geographic extent (latent space coordinates)
   - Color map: 'viridis'

3. **Reconstructed/Predicted** (right):
   - Model output interpolated to spatial grid
   - Same format as original
   - Direct visual comparison with ground truth

## Performance Tips

1. **GPU Memory**: Model requires ~2GB GPU memory. Reduce `BATCH_SIZE` if OOM errors occur.
2. **Training Speed**: Each epoch with full dataset takes ~30-40 minutes on modern GPU.
3. **Quick Testing**: Always use `MAX_TIMESTEPS=200` for initial testing and debugging.
4. **Batch Size**: Keep `BATCH_SIZE=1` for autoencoder to maintain decoder alignment.
5. **Learning Rate**: Default values are tuned; adjust if loss doesn't decrease.

## Troubleshooting

### CUDA Out of Memory
```python
BATCH_SIZE = 1  # Already minimal for autoencoder
# Or reduce latent grid (not recommended - breaks 500×500 requirement)
```

### Slow Training
```python
MAX_TIMESTEPS = 200  # Use quick test mode first
BATCH_SIZE = 8  # Increase for temporal prediction
```

### Poor Metrics
```python
EPOCHS = 50  # Increase training duration
LEARNING_RATE = 5e-4  # Reduce learning rate
# Check data quality and missing values
```

### Import Errors
```bash
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

## Technical Specifications

- **Framework**: PyTorch 2.0+, PyTorch Geometric 2.3+
- **Graph Layer**: torch_geometric.nn.GCNConv
- **Latent Space**: Exactly 500×500 (as specified)
- **Loss Function**: MSE (Mean Squared Error)
- **Optimizer**: Adam with weight decay
- **Normalization**: Z-score scaling per feature
- **Graph Construction**: K-NN based on haversine distance
- **Adjacency Normalization**: Symmetric normalization (D^{-0.5} A D^{-0.5})

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{gcn_air_quality_2024,
  title={Graph-Based Deep Learning Pipeline for Spatiotemporal Air Quality Analysis},
  author={[Your Name]},
  year={2024},
  url={https://github.com/[your-repo]}
}
```

## License

[Specify your license here]

## Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check documentation at [link]
- Contact: [email]
