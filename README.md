# CARLD on CLAD-C

This repository contains **CARLD** (**C**ontinual **A**daptive **R**einforcement **L**earning with **D**istillation), a continual learning model for CLAD-C classification.
## 1. Environment Setup

### 1.1 Python and dependencies

Recommended:
- Python 3.9+ (tested with modern PyTorch stacks),
- CUDA-enabled PyTorch when training on GPU (more than 16GB of VRAM needed).

Install the required packages:

```bash
pip install -r requirements.txt
```

### 1.2 External CLAD dependency

This project uses the official CLAD Python module from:
- https://github.com/VerwimpEli/CLAD

Clone CLAD locally:

```bash
git clone https://github.com/VerwimpEli/CLAD.git
```

Then set `benchmark.clad_repo_root` in `config/cladc_config.yaml` to that local path (details below).

## 2. Dataset Setup (CLAD-C)

This repository expects the CLAD-C data root in the format consumed by the official CLAD loader.

### 2.1 Obtain the data

Follow the official CLAD instructions and SODA10M access process referenced from the CLAD repository:
- https://github.com/VerwimpEli/CLAD

### 2.2 Expected directory layout

Set `benchmark.data_root` to the folder that contains `SSLAD-2D/`:

```text
<DATA_ROOT>/
  SSLAD-2D/
    labeled/
      train/
      val/
      test/
      annotations/
        instance_train.json
        instance_val.json
        instance_test.json
```

For this training pipeline specifically:
- required at minimum: `instance_train.json`, `instance_val.json` and matching image folders,

## 3. Configure This Repository

Edit `config/cladc_config.yaml`:

```yaml
benchmark:
  data_root: "/path/to/<DATA_ROOT>"
  clad_repo_root: "/path/to/CLAD"
```

## 4. Training

To run training:

```bash
python experiments/train_cladc.py
```

## 5. Data Loading Pipeline

1. `experiments/train_cladc.py` loads YAML config and builds benchmark via `create_cladc_benchmark(config)`.
2. `benchmarks/cladc.py` imports official `clad` and constructs the required data loaders.
3. Each CLAD dataset is wrapped by `CLADCDatasetWrapper`, to match the training pipeline.
4. Per-location evaluation loaders (`Citystreet`, `Countryroad`, `Highway`) are built inside the trainer from the combined validation split.

## 6. Model and Outputs

### 6.1 Backbone
- Backbone is `resnet50d` via `timm`.

### 6.2 Saved artifacts

Configured by `logging.save_dir` (default `./checkpoints/cladc`):
- `results_<timestamp>.txt` (final summary + hyperparameters + metrics),
- `final_model.pt` (model + trainer state),
- `final_model_rl.zip` (saved RL policy, from trainer checkpoint).

## 7. Project Structure

```text
clrl/
  agents/        # RL policy wrapper and environment
  benchmarks/    # CLAD-C benchmark adapter
  buffers/       # replay buffer + distillation
  config/        # YAML configs
  experiments/   # executable training scripts
  models/        # expandable ResNet implementation
  trainers/      # continual learning trainer
  utils/         # metrics and losses
```

## 8. Troubleshooting

- `ModuleNotFoundError: clad`:
  - check `benchmark.clad_repo_root` points to a valid CLAD clone.
- Missing annotation JSON files:
  - verify `benchmark.data_root` and expected `SSLAD-2D/labeled/annotations/*` layout.

For the CLAD benchmark itself, refer to the official repository:
- https://github.com/VerwimpEli/CLAD
