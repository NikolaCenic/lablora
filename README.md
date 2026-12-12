# LabLoRA: Hypernetwork-Generated LoRAs for Lab-Test-Informed ECG Analysis
<img width="1096" height="858" alt="main_figure" src="https://github.com/user-attachments/assets/417d3cb6-1e76-41d3-8763-ae9b74e38cdc" />

## Abstract
When patients come to triage with symptoms of cardiac disease, clinicians must quickly decide on further diagnostics. ECGs and lab tests are among the most readily available modalities in the emergency department, as they are non-invasive and fast to obtain. However, they are not yet reliable enough to be used for diagnosing coronary artery stenosis, a major cause of myocardial infarction. Instead, diagnosis of stenosis typically relies on invasive X-ray coronary angiography or coronary CT angiography, both of which involve radiation exposure. Since ECGs capture the electrical activity of the heart and lab tests reflect biochemical processes, jointly interpreting both may provide early indications of stenosis that could support triage and early diagnosis. To this end, we propose *LabLoRA*, a framework that classifies stenosis from a 10-second 12-lead ECG and three lab test values: troponin, creatinine, and potassium. LabLoRA uses hypernetworks to generate patient-specific low-rank adaptations from the values of the lab tests, which steer how the ECG is encoded. Moreover, new lab test types can be added post hoc by training only a new hypernetwork, without retraining the base model. We evaluate LabLoRA on a clinical cohort at six stenosis severity thresholds. With all three lab tests available, LabLoRA outperforms the ECG-only baselines at all thresholds, and a transformer-based fusion baseline at four of six. Among single lab tests, troponin yields the largest improvements, consistent with its central role in clinical practice. These results show that LabLoRA effectively combines the complementary information of ECGs and lab tests, a step toward non-invasive screening that could help spare patients unnecessary invasive procedures.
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
