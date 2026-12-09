import os
import json
import pandas as pd
import torch
import torch.utils.data
import wandb
import glob
import yaml
import numpy as np
import itertools
from upsetplot import from_memberships, UpSet
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from non_invasive_fusion.loss import BCELogits
from non_invasive_fusion.constants import TrainSetting, LabResultsSelection,MergeAdapters, TrainDatasets
from non_invasive_fusion.datasets.klinikum import KlinikumNonInvasiveDataset
from non_invasive_fusion.metrics import METRICS
from non_invasive_fusion.train import eval_epoch, prepare_batch
from non_invasive_fusion.utils import log_pie, log_lab_counts
from checkpoints_shared_head import runs_dict
from non_invasive_fusion.config_dataclass import load_config
from non_invasive_fusion.models import ConcatFuserLora, HypernetFuser, ECGWithLora
from non_invasive_fusion.models.hyperfuser_continual import HyperFuserContinual
from non_invasive_fusion.models.concat_fuser_ensemble import ConcatFuserEnsemble
from non_invasive_fusion.plot_merged_upset import plot_merged_upset_plots

def get_pt_file(model_dir):
    if not model_dir: return None
    pt_files = glob.glob(os.path.join(model_dir, "*.pt"))
    if not pt_files:
        raise ValueError("No .pt files found in " + model_dir)
    return pt_files[0]

def load_ecg_lora(model_dir, device, fold=None):
    config_path = os.path.join(model_dir, "config.yaml")
    cfg = load_config(config_path)
    
    num_tasks = 1
    if hasattr(cfg.data, 'tasks') and isinstance(cfg.data.tasks, (list, tuple)):
        num_tasks = len(cfg.data.tasks)
    elif hasattr(cfg.data, 'task') and isinstance(cfg.data.task, (list, tuple)):
        num_tasks = len(cfg.data.task)
        
    model = ECGWithLora(cfg=cfg, num_tasks=num_tasks).to(device)
    
    pt_dir = os.path.join(model_dir, f"fold_{fold}") if fold is not None else model_dir
    pt_file = get_pt_file(pt_dir)
    ckpt = torch.load(pt_file, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k.replace("_orig_mod.", "", 1)
        if ".qkv.base." in k:
            new_k = k.replace(".qkv.base.", ".qkv.")
            new_state_dict[new_k] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    return model, cfg

def load_concat_fuser_lora(model_dir, device, fold=None):
    config_path = os.path.join(model_dir, "config.yaml")
    cfg = load_config(config_path)
    
    num_tasks = 1
    if hasattr(cfg.data, 'tasks') and isinstance(cfg.data.tasks, (list, tuple)):
        num_tasks = len(cfg.data.tasks)
    elif hasattr(cfg.data, 'task') and isinstance(cfg.data.task, (list, tuple)):
        num_tasks = len(cfg.data.task)
        
    model = ConcatFuserLora(cfg=cfg, num_tasks=num_tasks).to(device)
    
    pt_dir = os.path.join(model_dir, f"fold_{fold}") if fold is not None else model_dir
    pt_file = get_pt_file(pt_dir)
    ckpt = torch.load(pt_file, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k.replace("_orig_mod.", "", 1)
        if ".qkv.base." in k:
            new_k = k.replace(".qkv.base.", ".qkv.")
            new_state_dict[new_k] = v
        else:
            new_state_dict[k] = v
            
    if "lab_results_pad_token" in new_state_dict and hasattr(model, "lab_results_pad_token"):
        if new_state_dict["lab_results_pad_token"].shape != model.lab_results_pad_token.shape:
            del new_state_dict["lab_results_pad_token"]
            
    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    return model, cfg

def load_hypernet(model_dir, device, fold=None):
    config_path = os.path.join(model_dir, "config.yaml")
    cfg = load_config(config_path)
    
    num_tasks = 1
    if hasattr(cfg.data, 'tasks') and isinstance(cfg.data.tasks, (list, tuple)):
        num_tasks = len(cfg.data.tasks)
    elif hasattr(cfg.data, 'task') and isinstance(cfg.data.task, (list, tuple)):
        num_tasks = len(cfg.data.task)
        
    model = HypernetFuser(cfg=cfg, num_tasks=num_tasks).to(device)
    
    pt_dir = os.path.join(model_dir, f"fold_{fold}") if fold is not None else model_dir
    pt_file = get_pt_file(pt_dir)
    ckpt = torch.load(pt_file, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k.replace("_orig_mod.", "", 1)
        if ".qkv.base." in k:
            new_k = k.replace(".qkv.base.", ".qkv.")
            new_state_dict[new_k] = v
        else:
            new_state_dict[k] = v
            
    if "lab_results_pad_token" in new_state_dict and hasattr(model, "lab_results_pad_token"):
        if new_state_dict["lab_results_pad_token"].shape != model.lab_results_pad_token.shape:
            del new_state_dict["lab_results_pad_token"]
            
    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    return model, cfg

TASKS = [
    'Stenosis',
]
LAB_TESTS = ['Troponin', 'Creatinine', 'Potassium']
THRESHOLDS = [  (25,90),(25,70), (50, 90), (70,70)] #, (50,70)]

def custom_load_hyperfuser_continual(config_dir, test_dirs, device, merge_adapters, fold):
    config_path = os.path.join(config_dir, "config.yaml")
    cfg = load_config(config_path)
    cfg.adapters.merge_adapters = MergeAdapters( merge_adapters)
    num_tasks = 1
    
    test_paths = {}
    for test_name, d in test_dirs.items():
        if d:
            pt_dir = os.path.join(d, f"fold_{fold}") if fold is not None else d
            test_paths[test_name] = get_pt_file(pt_dir)
        else:
            test_paths[test_name] = None
            
    model = HyperFuserContinual(cfg=cfg, num_tasks=num_tasks, test_paths=test_paths).to(device)
    model.eval()
    return model, cfg

def evaluate_model_single_fold(model_type, task, model_lab_test, eval_lab_results_selection, fold, threshold, override_model_dir=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    task_dict = runs_dict.get(task, {})
    if task == 'Stenosis':
        threshold_str = f'[{threshold[0]}, {threshold[1]}]'
        task_dict = task_dict.get(threshold_str, {})
        
    if model_type == 'concat_fuser_lora':
        approach_key = "CONCAT_FUSER_LORA"
        model_dir = override_model_dir or task_dict.get(approach_key, {}).get(model_lab_test, {}).get("model_dir")
        if not model_dir: return None
        model, cfg = load_concat_fuser_lora(model_dir, device, fold=fold)
    elif model_type == 'ecg_lora':
        approach_key = "ECG_LORA"
        model_dir = override_model_dir or task_dict.get(approach_key, {}).get(model_lab_test, {}).get("model_dir")
        if not model_dir: return None
        model, cfg = load_ecg_lora(model_dir, device, fold=fold)
    elif model_type == 'lablora':
        approach_key = "ADAPTERS"
        model_dir = override_model_dir or task_dict.get(approach_key, {}).get(model_lab_test, {}).get("model_dir")
        if not model_dir: return None
        model, cfg = load_hypernet(model_dir, device, fold=fold)
    elif model_type == 'concat_fuser_ensemble':
        approach_key = "CONCAT_FUSER_LORA"
        test_dirs = {
            'Troponin': task_dict.get(approach_key, {}).get("Troponin", {}).get("model_dir"),
            'Creatinine': task_dict.get(approach_key, {}).get("Creatinine", {}).get("model_dir"),
            'Potassium': task_dict.get(approach_key, {}).get("Potassium", {}).get("model_dir")
        }
        models = {}
        cfg = None
        for test_name, model_dir in test_dirs.items():
            if model_dir:
                m, current_cfg = load_concat_fuser_lora(model_dir, device, fold=fold)
                models[test_name] = m
                cfg = current_cfg
        if not models: return None
        model = ConcatFuserEnsemble(models).to(device)
        model.eval()
    elif model_type.startswith('lablora_continual'):
        approach_key = "ADAPTERS"
        test_dirs = {
            'Troponin': task_dict.get(approach_key, {}).get("Troponin", {}).get("model_dir"),
            'Creatinine': task_dict.get(approach_key, {}).get("Creatinine", {}).get("model_dir"),
            'Potassium': task_dict.get(approach_key, {}).get("Potassium", {}).get("model_dir")
        }
        config_dir = None
        for k, v in test_dirs.items():
            if v:
                config_dir = v
                break
        if not config_dir: return None
        merge_adapters  =model_type.split('-')[1]
        model, cfg = custom_load_hyperfuser_continual(config_dir, test_dirs, device,merge_adapters, fold=fold)
    else:
        raise ValueError(f"Unknown model_type {model_type}")
        
    setting = TrainSetting.TEST
    
    dataset = KlinikumNonInvasiveDataset(
        task=task,    
        setting=setting,
        lab_results_selection=eval_lab_results_selection,
        severity=threshold,
        use_lab_tests=True,
        ecg_seconds=cfg.ecg_encoder.seconds,
        num_of_samples=cfg.data.num_of_samples,
        fold=fold,
    )
        
    log_pie(dataset, "test")
    log_lab_counts(dataset, "test")
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=dataset.collate_fn,
    )
    
    criterion = BCELogits(pos_weight=dataset.pos_weights().to(device) if cfg.weighted_loss else None)
    
    def mock_image_logging(*args, **kwargs):
        pass
        
    print(f"Evaluating {model_type} for task {task} fold {fold} (Model trained on: {model_lab_test}, Evaluated on: {eval_lab_results_selection})...")
    
    metrics = eval_epoch(
        epoch=0,
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        prepare_batch=prepare_batch,
        image_log_func=mock_image_logging,
        log_prefix=setting.value.capitalize(),
        store_keys=["logits", "targets"],
        metrics=METRICS,
        cfg=cfg,
        verbose=True
    )
    
    return metrics

def evaluate_model_5_folds(model_type, task, model_lab_test, eval_lab_results_selection, threshold, run_name_prefix="", override_model_dir=None):
    config_dict = {
        "task": task,
        "model_type": model_type,
        "model_lab_test": model_lab_test,
        "eval_lab_results_selection": str(eval_lab_results_selection),
        "run_name_prefix": run_name_prefix,
        "threshold": str(threshold),
    }
    
    run_name = f"{run_name_prefix}_{model_type}_{task}_{model_lab_test}_{threshold}"
    wandb.init(project="non-invasive-stenosis-cls-eval", name=run_name, config=config_dict, reinit=True)
    
    all_metrics = []
    for fold in range(5):
        metrics = evaluate_model_single_fold(
            model_type=model_type,
            task=task,
            model_lab_test=model_lab_test,
            eval_lab_results_selection=eval_lab_results_selection,
            fold=fold,
            threshold=threshold,
            override_model_dir=override_model_dir
        )
        if metrics:
            all_metrics.append(metrics)
            fold_metrics = {f"fold_{fold}/{k}": v for k, v in metrics.items()}
            wandb.log(fold_metrics)
            
    if not all_metrics:
        wandb.finish()
        return None
        
    avg_metrics = {}
    keys_to_avg = [k for k, v in all_metrics[0].items() if isinstance(v, (int, float, np.number))]
    
    for key in keys_to_avg:
        values = [m[key] for m in all_metrics]
        mean_val = float(np.mean(values))
        avg_metrics[f"{key}_mean"] = mean_val
        avg_metrics[f"{key}_std"] = float(np.std(values))
        margin = float(1.96 * np.std(values) / np.sqrt(len(values)))
        avg_metrics[f"{key}_95ci"] = f"{mean_val * 100:.1f} +-[{(mean_val - margin) * 100:.1f}, {(mean_val + margin) * 100:.1f}]"
        
    for key in keys_to_avg:
        avg_metrics[key] = avg_metrics[f"{key}_95ci"]
        
    avg_metrics["Num Folds Evaluated"] = len(all_metrics)
    
    summary_dict = {f"mean/{k}": v for k, v in avg_metrics.items()}
    wandb.log(summary_dict)
    if wandb.run is not None:
        wandb.run.summary.update(summary_dict)
    wandb.finish()
    
    return avg_metrics

def write_results(results):
    if not results:
        return
    json_path = 'eval_shared_head_results.json'
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            try:
                existing_results = json.load(f)
            except:
                existing_results = []
    else:
        existing_results = []
    
    existing_results.extend(results)
    
    with open(json_path, 'w') as f:
        json.dump(existing_results, f, indent=4)
        
    csv_path = 'eval_shared_head_results.csv'
    df = pd.DataFrame(results)
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            df_existing = pd.read_csv(csv_path)
            df = pd.concat([df_existing, df], ignore_index=True)
        except pd.errors.EmptyDataError:
            pass
    df.to_csv(csv_path, index=False)
    print(f"Appended {len(results)} results to {json_path} and {csv_path}")

def eval_single_tests(threshold):
    print("\n--- Evaluating Single Lab Tests ---")
    results = []
    for task in TASKS:
        for model_type in ['lablora', 'concat_fuser_lora']:
            for lab_test in LAB_TESTS:
                try:
                    metrics = evaluate_model_5_folds(
                        model_type=model_type, 
                        task=task, 
                        model_lab_test=lab_test, 
                        eval_lab_results_selection=[lab_test],
                        threshold=threshold,
                        run_name_prefix="SINGLE_TEST"
                    )
                    if metrics:
                        row = {
                            'Evaluation Type': 'Single Test (Trained on 1, Eval on 1)',
                            'Task': task,
                            'Model Trained On': lab_test,
                            'Evaluated On': lab_test,
                            'Model Type': model_type,
                        }
                        row.update(metrics)
                        results.append(row)
                except Exception as e:
                    print(f"Error evaluating single test {model_type} {task} {lab_test}: {e}")
    write_results(results)

def eval_all_tests(threshold):
    print("\n--- Evaluating All 4 Tests Models ---")
    results = []
    for task in TASKS:
        for model_type in ['lablora', 'concat_fuser_lora']:
            try:
                metrics = evaluate_model_5_folds(
                    model_type=model_type, 
                    task=task, 
                    model_lab_test="All", 
                    eval_lab_results_selection=LabResultsSelection.ALL,
                    threshold=threshold,
                    run_name_prefix="ALL_TESTS"
                )
                if metrics:
                    row = {
                        'Evaluation Type': 'All Tests (Trained on All, Eval on All)',
                        'Task': task,
                        'Model Trained On': 'All',
                        'Evaluated On': 'All',
                        'Model Type': model_type,
                    }
                    row.update(metrics)
                    results.append(row)
            except Exception as e:
                print(f"Error evaluating all tests {model_type} {task}: {e}")
    write_results(results)

def eval_ensembles(threshold):
    print("\n--- Evaluating Ensembles and Continual Models ---")
    results = []
    for task in TASKS:
        for model_type in ['lablora_continual-rank_stack', 'concat_fuser_ensemble']:
            try:
                metrics = evaluate_model_5_folds(
                    model_type=model_type,
                    task=task,
                    model_lab_test="All Combinations",
                    eval_lab_results_selection=LabResultsSelection.ALL,
                    threshold=threshold,
                    run_name_prefix="ENSEMBLE"
                )
                if metrics:
                    row = {
                        'Evaluation Type': 'Ensemble (Combined 4 Single Models, Eval on All)',
                        'Task': task,
                        'Model Trained On': 'All 4 Separate',
                        'Evaluated On': 'All',
                        'Model Type': model_type,
                    }
                    row.update(metrics)
                    results.append(row)
            except Exception as e:
                print(f"Error evaluating ensemble {model_type} {task}: {e}")
    write_results(results)
    
def eval_ecg_lora(threshold):
    print("\n--- Evaluating ECG Lora Model ---")
    results = []
    for task in TASKS:
        try:
            metrics = evaluate_model_5_folds(
                model_type='ecg_lora',
                task=task,
                model_lab_test="All", # Based on checkpoint structure, the key is usually 'All'
                eval_lab_results_selection=LabResultsSelection.ALL, # The selection doesn't affect ECG alone much, but needed to not break the batch prepare
                threshold=threshold,
                run_name_prefix="ECG_LORA"
            )
            if metrics:
                row = {
                    'Evaluation Type': 'ECG Lora (No Lab Tests)',
                    'Task': task,
                    'Model Trained On': 'None',
                    'Evaluated On': 'None',
                    'Model Type': 'ecg_lora',
                }
                row.update(metrics)
                results.append(row)
        except Exception as e:
            print(f"Error evaluating ecg lora {task}: {e}")
    write_results(results)

def eval_combinations_and_plot(threshold):
    print("\n--- Evaluating All Combinations & Plotting ---")
    results = []
    
    models_to_eval = [
        ('ecg_lora', 'All', 'ECG Lora'),
        ('concat_fuser_ensemble', 'All Combinations', 'Concat Fuser Ensemble'),
        ('concat_fuser_lora', 'All', 'Concat Fuser (Trained on 3 tests)'),
        ('lablora', 'All', 'Lablora (Trained on 3 tests)'),
        ('lablora_continual-rank_stack', 'All Combinations', 'Lablora Continual (Rank Stack)'),
        #('lablora', 'Troponin', 'Lablora (Troponin only)')
    ]
    
    for task in TASKS:
        task_data = {}
        ecg_lora_metrics = None
        for r in range(1, len(LAB_TESTS) + 1):
            for comb in itertools.combinations(LAB_TESTS, r):
                comb_list = list(comb)
                comb_name = " + ".join(comb_list)
                
                for model_type, model_lab_test, display_name in models_to_eval:
                    if display_name not in task_data:
                        task_data[display_name] = {'auc_mean': [], 'auc_std': [], 'memberships': []}
                        
                    try:
                        if display_name == 'ECG Lora' and ecg_lora_metrics is not None:
                            metrics = ecg_lora_metrics
                        else:
                            metrics = evaluate_model_5_folds(
                                model_type=model_type,
                                task=task,
                                model_lab_test=model_lab_test,
                                eval_lab_results_selection=comb_list,
                                threshold=threshold,
                                run_name_prefix="COMBINATIONS"
                            )
                            if display_name == 'ECG Lora' and metrics is not None:
                                ecg_lora_metrics = metrics

                        if metrics:
                            row = {
                                'Evaluation Type': 'Combinations',
                                'Task': task,
                                'Model Trained On': model_lab_test,
                                'Evaluated On': comb_name,
                                'Model Type': model_type,
                                'Display Name': display_name,
                                'Threshold': str(threshold)
                            }
                            row.update(metrics)
                            results.append(row)
                            
                            auc_mean = metrics.get(f'{task} AUC_mean', 0)
                            auc_std = metrics.get(f'{task} AUC_std', 0)
                            
                            task_data[display_name]['auc_mean'].append(auc_mean)
                            task_data[display_name]['auc_std'].append(auc_std)
                            task_data[display_name]['memberships'].append(comb_list)
                            
                    except Exception as e:
                        print(f"Error evaluating combination {comb_name} for {model_type} {task}: {e}")
        
        threshold_str = f"{threshold[0]}_{threshold[1]}"
        json_filename = f"combinations_results_task_{task}_threshold_{threshold_str}.json"
        with open(json_filename, "w") as f:
            json.dump(results, f, indent=4)
            
        if not task_data:
            continue
            
        first_model_data = list(task_data.values())[0]
        if not first_model_data['memberships']:
            continue
            
        memberships = first_model_data['memberships']
        
        dummy_auc = [1] * len(memberships)
        upset_df = pd.DataFrame({'auc': dummy_auc})
        upset_data = from_memberships(memberships, data=upset_df)
        
        fig = plt.figure(figsize=(12, 8))
        upset = UpSet(upset_data, sum_over='auc', sort_by='degree', show_counts=False, totals_plot_elements=0)
        
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            axes = upset.plot(fig=fig)
        
        intersections_ax = axes['intersections']
        intersections_ax.clear()
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(models_to_eval)))
        
        for c_idx, (model_type, model_lab_test, display_name) in enumerate(models_to_eval):
            if display_name not in task_data or not task_data[display_name]['auc_mean']:
                continue
                
            y_mean_raw = task_data[display_name]['auc_mean']
            y_std_raw = task_data[display_name]['auc_std']
            
            y_mean_series = pd.Series(y_mean_raw, index=upset_data.index)
            y_std_series = pd.Series(y_std_raw, index=upset_data.index)
            
            y_mean_ordered = y_mean_series.loc[upset.intersections.index].values
            y_std_ordered = y_std_series.loc[upset.intersections.index].values
            
            x = np.arange(len(y_mean_ordered))
            
            linestyle = '--' if display_name == 'ECG Lora' else '-'
            
            intersections_ax.plot(x, y_mean_ordered, marker='o', linestyle=linestyle, label=display_name, color=colors[c_idx], linewidth=2)
            intersections_ax.fill_between(x, y_mean_ordered - y_std_ordered, y_mean_ordered + y_std_ordered, color=colors[c_idx], alpha=0.2)
            
        intersections_ax.set_ylabel('AUC ROC')
        intersections_ax.set_title(f'{task} (Threshold: {threshold})')
        intersections_ax.grid(axis='y', linestyle='--', alpha=0.7)
        intersections_ax.legend(loc='lower left', fontsize='small')
        
        #plot_filename = f"combinations_upset_plot_task_{task}_threshold_{threshold_str}.png"
        #plt.savefig(plot_filename, bbox_inches='tight')
        #plt.close()

def evaluate_lablora_continual_specific(test_dirs, task, threshold, merge_adapters, fold):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config_dir = next(iter(test_dirs.values()))
    model, cfg = custom_load_hyperfuser_continual(config_dir, test_dirs, device, merge_adapters, fold=fold)
    
    setting = TrainSetting.TEST
    eval_lab_results_selection = ['Troponin', 'Potassium', 'Creatinine']
    
    dataset = KlinikumNonInvasiveDataset(
        task=task,    
        setting=setting,
        lab_results_selection=eval_lab_results_selection,
        severity=threshold,
        use_lab_tests=True,
        ecg_seconds=cfg.ecg_encoder.seconds,
        num_of_samples=cfg.data.num_of_samples,
        fold=fold,
    )
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=dataset.collate_fn,
    )
    
    criterion = BCELogits(pos_weight=dataset.pos_weights().to(device) if cfg.weighted_loss else None)
    
    def mock_image_logging(*args, **kwargs):
        pass
        
    metrics = eval_epoch(
        epoch=0,
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        prepare_batch=prepare_batch,
        image_log_func=mock_image_logging,
        log_prefix=setting.value.capitalize(),
        store_keys=["logits", "targets"],
        metrics=METRICS,
        cfg=cfg,
        verbose=True
    )
    
    return metrics

def eval_lablora_continual_rank_study():
    print("\n--- Evaluating HyperLora Continual Rank Study ---")
    
    rank_models = {
        16: {
            (25, 90): {
                'troponin': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_09:14:23-lpmq-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90",
                'potassium': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_12:25:53-lthc-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90",
                'creatinine': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_11:51:02-jkzt-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90"
            },
            (70, 70): {
                'troponin': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_09:14:24-dgaq-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_70-70",
                'potassium': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_12:26:34-thxx-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_70-70",
                'creatinine': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_11:51:33-jlon-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_70-70"
            }
        },
        32: {
            (25, 90): {
                'troponin': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_15:03:04-mfkj-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90",
                'potassium': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_18:19:59-oxgq-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90",
                'creatinine': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_17:08:51-bgzw-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90"
            },
            (70, 70): {
                'troponin': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_15:38:14-flel-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_70-70",
                'potassium': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_18:55:39-qppl-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_70-70",
                'creatinine': "/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/12_08_17:44:50-inta-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_70-70"
            }
        }
    }
    
    task = 'Stenosis'
    results = []
    
    for rank, thresholds in rank_models.items():
        for threshold, tests in thresholds.items():
            test_dirs = {
                'Troponin': tests['troponin'],
                'Potassium': tests['potassium'],
                'Creatinine': tests['creatinine']
            }
            
            run_name = f"RANK_STUDY_rank_{rank}_{threshold}"
            wandb.init(project="non-invasive-stenosis-cls-eval", name=run_name, config={
                "rank": rank,
                "threshold": threshold,
                "model_type": "lablora_continual-rank_stack"
            }, reinit=True)
            
            all_metrics = []
            for fold in range(5):
                metrics = evaluate_lablora_continual_specific(
                    test_dirs=test_dirs,
                    task=task,
                    threshold=threshold,
                    merge_adapters='rank_stack',
                    fold=fold
                )
                if metrics:
                    all_metrics.append(metrics)
                    fold_metrics = {f"fold_{fold}/{k}": v for k, v in metrics.items()}
                    wandb.log(fold_metrics)
            
            if all_metrics:
                avg_metrics = {}
                keys_to_avg = [k for k, v in all_metrics[0].items() if isinstance(v, (int, float, np.number))]
                for key in keys_to_avg:
                    values = [m[key] for m in all_metrics]
                    mean_val = float(np.mean(values))
                    avg_metrics[f"{key}_mean"] = mean_val
                    avg_metrics[f"{key}_std"] = float(np.std(values))
                    margin = float(1.96 * np.std(values) / np.sqrt(len(values)))
                    avg_metrics[f"{key}_95ci"] = f"{mean_val * 100:.1f} +-[{(mean_val - margin) * 100:.1f}, {(mean_val + margin) * 100:.1f}]"
                
                for key in keys_to_avg:
                    avg_metrics[key] = avg_metrics[f"{key}_95ci"]
                
                avg_metrics["Num Folds Evaluated"] = len(all_metrics)
                summary_dict = {f"mean/{k}": v for k, v in avg_metrics.items()}
                wandb.log(summary_dict)
                if wandb.run is not None:
                    wandb.run.summary.update(summary_dict)
                
                row = {
                    'Evaluation Type': 'Rank Study',
                    'Task': task,
                    'Rank': rank,
                    'Threshold': str(threshold),
                    'Model Type': 'lablora_continual-rank_stack',
                }
                row.update(avg_metrics)
                results.append(row)
            
            wandb.finish()
            
    write_results(results)

def eval_ablation_study():
    print("\n--- Evaluating Ablation Study Models ---")
    threshold = (25, 90)
    task = 'Stenosis'
    
    ablation_models = [
        ('lablora', 'Potassium', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:38-sdfd-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90'),
        ('lablora', 'Troponin', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:37-kpsv-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90'),
        ('lablora', 'Creatinine', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:37-ljml-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90'),
        ('lablora', 'All', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:37-pqik-KLINIKUM-Approach.ADAPTERS-ECGEncoderType.OTIS_V2_base_fourier_25-90'),
        ('concat_fuser_lora', 'Potassium', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:36-dqmd-KLINIKUM-Approach.CONCAT_FUSER_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-90'),
        ('concat_fuser_lora', 'Troponin', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:36-nipx-KLINIKUM-Approach.CONCAT_FUSER_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-90'),
        ('concat_fuser_lora', 'Creatinine', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:36-dwkf-KLINIKUM-Approach.CONCAT_FUSER_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-90'),
        ('concat_fuser_lora', 'All', '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/11_30_12:22:36-lzex-KLINIKUM-Approach.CONCAT_FUSER_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-90')
    ]
    
    results = []
    for model_type, test_name, model_path in ablation_models:
        try:
            metrics = evaluate_model_5_folds(
                model_type=model_type, 
                task=task, 
                model_lab_test=test_name, 
                eval_lab_results_selection=LabResultsSelection.ALL if test_name == 'All' else [test_name],
                threshold=threshold,
                run_name_prefix="ABLATION_FROZEN_VS_TRAINED_HEAD",
                override_model_dir=model_path
            )
            if metrics:
                row = {
                    'Evaluation Type': f'Ablation Study ({model_type} {test_name})',
                    'Task': task,
                    'Model Trained On': test_name,
                    'Evaluated On': test_name if test_name != 'All' else 'All',
                    'Model Type': model_type,
                }
                row.update(metrics)
                results.append(row)
        except Exception as e:
            print(f"Error evaluating ablation {model_type} {test_name}: {e}")
            
    write_results(results)

if __name__ == '__main__':
    eval_lablora_continual_rank_study()
    #eval_ablation_study()
    exit()
    for threshold in [(25,50)]:# THRESHOLDS:
        #eval_ecg_lora(threshold=threshold)
        eval_single_tests(threshold=threshold)
        eval_all_tests(threshold=threshold)
        eval_ensembles(threshold=threshold)
        eval_combinations_and_plot(threshold=threshold)
        #pass
    #plot_merged_upset_plots([*THRESHOLDS[:2]]*2, output_filename="merged_upset_plots_all.png")
    #plot_merged_upset_plots(THRESHOLDS[:2], output_filename="merged_upset_plots_all.png")
    #plot_merged_upset_plots(THRESHOLDS, output_filename="merged_upset_plots_all.png")
    
