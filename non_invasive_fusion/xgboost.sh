conda activate stenosis
export PYTHONPATH='/home/nikolac/non-invasive-stenosis-cls:/home/nikolac/non-invasive-stenosis-cls/ecg/otis'
export CUBLAS_WORKSPACE_CONFIG=:4096:8 

CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=all  suffix=ALL_70
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=emergency  suffix=EMERGENCY_70
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=troponin  suffix=troponin_70
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py modality=ecg suffix=ECG_70



CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=all severity=[50,90] suffix=ALL_50_99
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=emergency severity=[50,90] suffix=EMERGENCY_50_99
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=troponin  severity=[50,90] suffix=troponin_50_99
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py modality=ecg  severity=[50,90] suffix=ECG_50_90


CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=all severity=[0,50] suffix=ALL_0_50
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=emergency severity=[0,50] suffix=EMERGENCY_0_50
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py lab_results_selection=troponin  severity=[0,50] suffix=troponin_0_50
CUDA_VISIBLE_DEVICES=5 python train_xgboost.py modality=ecg  severity=[0,50] suffix=ECG_0_50
