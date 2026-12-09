# LabLoRA: Hypernetwork-Generated LoRAs for Lab-Test-Informed ECG Analysis
<img width="1133" height="860" alt="main_figure" src="https://github.com/user-attachments/assets/309aed32-aff5-4843-9321-ea45d5f5654b" />

## Abstract
Coronary artery stenosis, the narrowing of the coronary arteries, is a leading cause of myocardial infarction and a major contributor to cardiovascular mortality. The gold standard for diagnosing stenosis is X-ray coronary angiography, which, while highly accurate, is invasive, so it is only performed on patients with a strong clinical indication of stenosis. In contrast, electrocardiograms (ECGs) and lab tests are non-invasive and routinely acquired, and are part of the initial screening tests used to decide whether angiography is necessary. However, the diagnostic accuracy of clinicians based on only ECGs and lab tests remains limited, so a model that reliably predicts stenosis from these inexpensive tests would directly support early diagnosis. To this end, we propose LabLoRA, a hypernetwork-based framework that classifies stenosis using a 12-lead ECG and three lab test values: troponin, potassium, and creatinine. LabLoRA relies on sample-specific low-rank adaptations, generated from the lab tests, that enrich the diagnostic signal of the ECG. Moreover, LabLoRA is designed such that new lab tests can be added post hoc, without retraining the base model. We evaluate LabLoRA on stenosis classification using a clinical cohort across six severity thresholds. Using all three lab tests, LabLoRA outperforms the ECG-only baselines at all thresholds and achieves a higher AUC than a transformer-based fusion baseline at four of six thresholds. Among single lab tests, troponin yields the largest performance improvements. Such results show that LabLoRA effectively combines the complementary information from lab tests with the ECG signal, and is a step toward reliable non-invasive screening that spares patients from unnecessary invasive procedures.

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

To start training, navigate to the `non_invasive_fusion` directory and run the training script. We use Hydra for configuration management, meaning you can easily override parameters directly from the command line.

```bash
cd non_invasive_fusion

# Default training run
python train.py

# Example with parameterized options:
# Set the model approach, number of epochs, batch size, and the stenosis severity threshold
python train.py approach=adapters epochs=50 batch_size=32 data.severity="[50,90]"
```
You can find and adjust all available configuration parameters in `non_invasive_fusion/config.yaml` or `non_invasive_fusion/config_dataclass.py`.

### Evaluation

To evaluate a single trained model, use the evaluation script inside `non_invasive_fusion`. You must provide the path to the directory containing the model checkpoint (`.pt` file) and its corresponding `config.yaml`.

```bash
cd non_invasive_fusion

# Evaluate on the test set (default)
python eval.py path/to/your/model_dir

# Evaluate on a specific split (e.g., the validation set)
python eval.py path/to/your/model_dir --setting val
```

### Note
Ensure that the data is properly placed in the expected directories (or paths updated in `non_invasive_fusion/config.yaml` / `non_invasive_fusion/config_dataclass.py`).
