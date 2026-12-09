from non_invasive_fusion.datasets.klinikum import KlinikumNonInvasiveDataset
from non_invasive_fusion.constants import TrainSetting, RELEVANT_LAB_TEST
from non_invasive_fusion.utils import set_seed, log_pie
from torch.utils.data import DataLoader
try:
    from ecg.encoder import ECGEncoder
except ImportError:
    ECGEncoder = None
import math
import hydra
import wandb
from datetime import datetime
import os
import string
import random
from omegaconf import OmegaConf
from tqdm import tqdm
import xgboost as xgb
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
import scipy.stats as st

def create_loader(cfg, fold):
    train_dataset = KlinikumNonInvasiveDataset(
        setting=TrainSetting.TRAIN,
        lab_results_selection=cfg.lab_results_selection,
        ecg_seconds=10,
        severity=cfg.severity,
        fold=fold,
        require_all_tests=False
    )
    test_dataset = KlinikumNonInvasiveDataset(
        setting=TrainSetting.TEST,
        lab_results_selection=cfg.lab_results_selection,
        ecg_seconds=10,
        severity=cfg.severity,
        fold=fold,
        require_all_tests=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        drop_last=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=KlinikumNonInvasiveDataset.collate_fn_xboost,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        drop_last=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=KlinikumNonInvasiveDataset.collate_fn_xboost,
    )
    
    log_pie(train_dataset, f"train_fold_{fold}")
    log_pie(test_dataset, f"test_fold_{fold}")

    return train_loader, test_loader

@hydra.main(config_path=".", config_name="train_xgboost_config.yaml", version_base="1.3")
def train_xgboost(cfg):
    
    run_id = "".join(random.choices(string.ascii_lowercase, k=4))
    timestamp = datetime.now().strftime("%m_%d_%H:%M:%S")
    suffix_str = f"-{cfg.suffix.upper()}" if getattr(cfg, 'suffix', None) else ""
    
    # Format severity for filename
    sev_str = str(cfg.severity).replace(" ", "").replace(",", "-").replace("[", "").replace("]", "")
    run_name = f"xgboost_{cfg.modality}-{timestamp}-{run_id}-sev_{sev_str}{suffix_str}"
    
    model_dir = os.path.join("non-invasive-training", run_name)
    os.makedirs(model_dir, exist_ok=True)
    
    wandb.init(
        project="non-invasive-stenosis-cls-non_invasive_fusion",
        name=run_name,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    set_seed(cfg.seed)
    
    if cfg.modality == 'ecg':
        encoder = None # We use handcrafted features now
    else:
        encoder = None

    from non_invasive_fusion.xgboost_ecg_features import ecg_features, FEATURE_NAMES

    def get_features_and_labels(loader, encoder, all_keys=None):
        all_features = []
        all_labels = []
        for batch in tqdm(loader, total=len(loader), desc='XGBoost features aggregation'):
            all_labels.append(batch['targets'].cpu().numpy())
            if cfg.modality == 'ecg':
                batch_features = []
                for i in range(batch['ecg'].shape[0]):
                    ecg_np = batch['ecg'][i].cpu().numpy()
                    if ecg_np.ndim == 3 and ecg_np.shape[0] == 1:
                        ecg_np = ecg_np.squeeze(0)
                    feat_dict = ecg_features(ecg_np, fs=500)
                    batch_features.append([feat_dict[k] for k in FEATURE_NAMES])
                all_features.append(np.array(batch_features))
            elif cfg.modality == 'lab_results':
                all_features.extend(batch['lab_results'])
                
        if cfg.modality == 'lab_results':
            if all_keys is None:
                # Use only the 3 relevant lab tests (Creatinine, Potassium, Troponin)
                all_keys = sorted(list(RELEVANT_LAB_TEST.keys()))
            
            features = np.array([[next((t['value'] for t in lab_tests if t['name'] == k), math.nan) for k in all_keys] for lab_tests in all_features])
            labels = np.concatenate(all_labels)
        else:
            features = np.concatenate(all_features)
            labels = np.concatenate(all_labels)
            
        print(f'Shape Features: {features.shape} Labels: {labels.shape}')
        return features, labels, all_keys

    fold_metrics = []
    
    # 5-fold cross-validation
    for fold in range(5):
        print(f"\n--- Training on Fold {fold} ---")
        train_loader, test_loader = create_loader(cfg, fold)
        
        X_train, y_train, all_keys = get_features_and_labels(train_loader, encoder)
        X_test, y_test, _ = get_features_and_labels(test_loader, encoder, all_keys=all_keys)

        model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            use_label_encoder=False,
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            gamma=cfg.gamma,
            random_state=cfg.seed
        )

        model.fit(X_train, y_train)

        # Evaluate model on test data for this fold
        y_test_pred_proba = model.predict_proba(X_test)[:, 1]
        y_test_pred = model.predict(X_test)
        
        tn = np.sum((y_test == 0) & (y_test_pred == 0))
        fp = np.sum((y_test == 0) & (y_test_pred == 1))
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        test_metrics = {
            'auc': roc_auc_score(y_test, y_test_pred_proba),
            'accuracy': accuracy_score(y_test, y_test_pred),
            'f1': f1_score(y_test, y_test_pred, zero_division=0),
            'precision': precision_score(y_test, y_test_pred, zero_division=0),
            'recall': recall_score(y_test, y_test_pred, zero_division=0),
            'sensitivity': recall_score(y_test, y_test_pred, zero_division=0),
            'specificity': specificity
        }
        
        wandb.log({f"Fold_{fold}_Test/{k}": v for k, v in test_metrics.items()})
        fold_metrics.append(test_metrics)
        
        model_path = os.path.join(model_dir, f"xgboost_model_fold_{fold}.json")
        model.save_model(model_path)
        
    print(f"\n--- Final Results over 5 Folds ---")
    aggregated_metrics = {}
    summary_dict = {}
    
    for key in fold_metrics[0].keys():
        values = [m[key] for m in fold_metrics]
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1)
        
        # 95% Confidence Interval Calculation
        margin = 1.96 * std_val / np.sqrt(len(values))
        ci_str = f"{mean_val * 100:.1f} +-[{(mean_val - margin) * 100:.1f}, {(mean_val + margin) * 100:.1f}]"
        
        aggregated_metrics[f"Mean_Test/{key}_mean"] = mean_val
        aggregated_metrics[f"Mean_Test/{key}_ci"] = margin
        
        summary_dict[f"Mean_Test/{key}_95ci"] = ci_str
        summary_dict[f"Mean_Test/{key}"] = ci_str
        
        print(f"{key}: {mean_val:.4f} ± {margin:.4f}  | {ci_str}")
        
    wandb.log(aggregated_metrics)
    if wandb.run is not None:
        wandb.run.summary.update(summary_dict)
    wandb.finish()

if __name__ == '__main__':
    train_xgboost()