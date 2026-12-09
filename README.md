# LabLoRA: Non-Invasive Stenosis Classification

This codebase provides the official implementation for the paper on Non-Invasive Stenosis Classification using LabLoRA. It integrates multimodal data including ECG, Echocardiogram, and Laboratory test results to classify varying degrees of stenosis.

## Environment Setup

To recreate the environment, you can use Python 3.10+ and install the dependencies listed in `requirements.txt`.

We recommend using a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Code

### Training

To start training, navigate to the `non_invasive_fusion` directory and run the training script. We use Hydra for configuration management.

```bash
cd non_invasive_fusion
python train.py
```

You can also use the provided shell scripts for specific runs, for example:
```bash
./run_lablora_continual_all_cause.sh
```
Or for XGBoost models:
```bash
./xgboost.sh
```

### Evaluation

To evaluate the shared head or other models, use the evaluation scripts inside `non_invasive_fusion`:

```bash
cd non_invasive_fusion
python eval_shared_head.py
```

Or for subset evaluations:
```bash
./run_eval_subsets.sh
```

### Note
Ensure that the data is properly placed in the expected directories (or paths updated in `non_invasive_fusion/config.yaml` / `non_invasive_fusion/config_dataclass.py`).
