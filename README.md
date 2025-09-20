# Multi-Agent Trajectory Prediction for Autonomous Driving

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository implements robust trajectory prediction models for autonomous driving scenarios. The project features multiple model architectures including VectorNet-style graph neural networks, Transformer-based models, and raster-based CNN models (ChannelViT/HybridNet), all trained and evaluated on the nuPlan dataset.

The models are designed to handle challenging real-world conditions including sensor noise, occlusion, and motion blur through domain randomization and robust training techniques.

## Project Structure

```
├── src/trajpred_project/          # Main source code
│   ├── config/                   # Configuration management
│   ├── vector_transformer/       # VectorNet and Transformer models
│   ├── channel_vit_hybridnet/    # Raster-based CNN models (nuPlan integration)
│   ├── training/                 # Professional training framework
│   ├── evaluation/               # Model evaluation framework
│   └── utils/                    # Utilities (logging, checkpointing, etc.)
├── scripts/                      # Training, evaluation, and data processing scripts
├── notebooks/                    # Jupyter notebooks for visualization and analysis
├── docs/                         # Documentation
└── env/environment.yml           # Conda environment specification
```

## Quick Start

### 1. Environment Setup

```bash
# Create and activate conda environment
conda env create -f env/environment.yml
conda activate trajpred-trajectory-prediction

# Add project to Python path
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

### 2. Configure Paths (Optional)

Set environment variables for custom data paths:

```bash
export NUPLAN_DATA_PATH="/path/to/nuplan/data"
export NUPLAN_MAP_PATH="/path/to/nuplan/maps"
export NUPLAN_SAVE_PATH="/path/to/processed/data"
export MODEL_WEIGHTS_PATH="/path/to/model/weights"
```

### 3. Data Processing

```bash
# Process nuPlan data to graph format for VectorNet
python scripts/process_nuplan_data.py
```

### 4. Training

```bash
# Train VectorNet model (recommended - professional implementation)
python scripts/train_vectornet_refactored.py

# Resume from checkpoint
python scripts/train_vectornet_refactored.py --resume /path/to/checkpoint.pth

# Train Transformer model
python scripts/train_transformer_vectornet.py

# Train with original scripts (legacy)
python scripts/train_vectornet.py
```

### 5. Evaluation

```bash
# Evaluate a single model
python scripts/evaluate_model.py --checkpoint /path/to/model.pth --model-type vectornet

# Evaluate with robustness testing (includes noise, blur, occlusion)
python scripts/evaluate_model.py --checkpoint /path/to/model.pth --model-type vectornet --save-predictions

# Compare multiple models
python scripts/evaluate_model.py --checkpoint-dir /path/to/checkpoints/

# Skip robustness evaluation for faster results
python scripts/evaluate_model.py --checkpoint /path/to/model.pth --no-robustness
```
 
## Key Features

- **Multiple Model Architectures**: VectorNet (GNN), Transformer, and CNN-based approaches
- **Noise Robustness**: Models trained with domain randomization to handle realistic sensor conditions
- **Professional Training Framework**: Proper error handling, logging, checkpointing, and early stopping
- **Comprehensive Evaluation**: Includes standard metrics (ADE/FDE) and robustness testing
- **Simple Setup**: Single conda environment with all dependencies managed
- **Modular Design**: Clean separation of data processing, training, and evaluation components

## Model Architectures

### VectorNet
- Graph Neural Network processing vectorized HD maps and agent trajectories
- Hierarchical subgraph and global graph attention mechanisms
- Avoids lossy rendering while maintaining spatial relationships

### Transformer
- Attention-based architecture for polyline processing
- Global pooling for trajectory prediction
- Efficient processing of variable-length sequences

### Raster Models
- CNN backbone (ResNet/EfficientNet) with trajectory prediction head
- Processes Bird's Eye View (BEV) representations
- Integrated with nuPlan devkit for end-to-end training

## Evaluation Metrics

- **Average Displacement Error (ADE)**: Mean L2 distance over all time steps
- **Final Displacement Error (FDE)**: L2 distance at final prediction step
- **Robustness Testing**: Performance under various noise conditions (Gaussian noise, blur, occlusion)

## Dataset

This project uses the **nuPlan dataset**, a large-scale autonomous driving dataset with:
- 1,500+ hours of real-world urban driving data
- High-resolution Bird's Eye View (BEV) scenes
- Detailed HD maps and agent trajectories
- Traffic light states and semantic information
- Diverse driving scenarios (intersections, merges, turns)

## Output Structure

All training and evaluation outputs are organized as follows:
```
models/weights/          # Model checkpoints
data/processed/          # Processed nuPlan data
evaluation_results/      # Evaluation outputs and metrics
logs/                    # Training and evaluation logs
```

## References

- [VectorNet: Encoding HD Maps and Agent Dynamics from Vectorized Representation](https://arxiv.org/abs/2005.04259)
- [nuPlan Dataset](https://www.nuscenes.org/nuplan)
- [nuPlan DevKit](https://github.com/motional/nuplan-devkit)

## License

This project is licensed under the MIT License.
