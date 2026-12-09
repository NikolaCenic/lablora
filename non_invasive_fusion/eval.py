import os
import glob
import sys
import argparse
import itertools
import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from omegaconf import OmegaConf, ListConfig
import hydra
from hydra import compose, initialize
import warnings
from non_invasive_fusion.loss import BCELogits
from hydra.core.global_hydra import GlobalHydra
import wandb

from non_invasive_fusion.constants import RELEVANT_LAB_TEST, TrainSetting, LabResultsSelection, Approach, TrainDatasets
from non_invasive_fusion.datasets.klinikum import KlinikumNonInvasiveDataset
from non_invasive_fusion.datasets.mimic import MIMICNonInvasiveDataset
from non_invasive_fusion.models import ConcatFuser, HypernetFuser, ECGWithLora, ConcatFuserLora, HypernetConcatFuser
from non_invasive_fusion.utils import create_loaders
from non_invasive_fusion.train import adapt_config, eval_epoch, prepare_batch
from non_invasive_fusion.metrics import METRICS
from non_invasive_fusion.config_dataclass import load_config
from upsetplot import from_memberships, UpSet

# Ignore pandas deprecation warnings from upsetplot
warnings.simplefilter(action='ignore', category=FutureWarning)

def get_combinations():
    lab_tests = list(RELEVANT_LAB_TEST.keys())
    combinations = []
    for i in range(1, len(lab_tests) + 1):
        for combo in itertools.combinations(lab_tests, i):
            combinations.append(list(combo))
    return combinations

def load_model_from_dir(model_dir):
    config_path = os.path.join(model_dir, "config.yaml")
    cfg = load_config(config_path)
    
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    model_cls_dict = {Approach.ADAPTERS:HypernetFuser,
                          Approach.ADAPTERS_CONCAT_FUSER:HypernetConcatFuser,
                          Approach.CONCAT:ConcatFuser,
                          Approach.CONCAT_FUSER_LORA:ConcatFuserLora,
                          Approach.ECG_LORA:ECGWithLora}
    # Determine num_tasks
    num_tasks = 1
    if hasattr(cfg.data, 'tasks') and isinstance(cfg.data.tasks, (list, ListConfig)):
        num_tasks = len(cfg.data.tasks)
    elif hasattr(cfg.data, 'task') and isinstance(cfg.data.task, (list, ListConfig)):
        num_tasks = len(cfg.data.task)
    
    model = model_cls_dict[cfg.approach](cfg=cfg, num_tasks=num_tasks).to(device)
    
    pt_files = glob.glob(os.path.join(model_dir, "*.pt"))
    if not pt_files:
        raise ValueError("No .pt files found in " + model_dir)
    pt_file = pt_files[0]
    ckpt = torch.load(pt_file, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    
    # Fix potential key mismatches (e.g., qkv.base.weight -> qkv.weight)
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
            print(f"Skipping lab_results_pad_token due to size mismatch: {new_state_dict['lab_results_pad_token'].shape} vs {model.lab_results_pad_token.shape}")
            del new_state_dict["lab_results_pad_token"]
    
    model.load_state_dict(new_state_dict, strict=True)
    print(f'Model loaded from {pt_file}')    
    model.eval()
    return model, cfg, device

def evaluate_combinations(model_dir, setting, dataset_type):
    model, cfg, device = load_model_from_dir(model_dir)
    
    # Initialize dataset with all lab tests
    print(dataset_type)
    if dataset_type == TrainDatasets.KLINIKUM:
        dataset = KlinikumNonInvasiveDataset(
            task=cfg.data.task,
            setting=setting,
            ecg_seconds=cfg.ecg_encoder.seconds,
            lab_results_selection=LabResultsSelection.ALL,
            num_of_samples=cfg.data.num_of_samples,
            severity=cfg.data.severity,
            use_lab_tests=cfg.data.get('use_lab_tests',True)
        )
    elif dataset_type == TrainDatasets.MIMIC:
        dataset = MIMICNonInvasiveDataset(
            ecg_encoder_type=cfg.ecg_encoder.encoder_type,
            
            task=cfg.data.task,    
            setting=setting,
            ecg_seconds=cfg.ecg_encoder.seconds,
            lab_results_selection=LabResultsSelection.ALL,
            num_of_samples=cfg.data.num_of_samples,
            use_lab_tests=cfg.data.get('use_lab_tests',True)
        )
    else:
        raise ValueError(f'Wrong dataset: {dataset_type}')
    
    combinations = get_combinations()
    results = []
    
    criterion = BCELogits(pos_weight=dataset.pos_weights().to(device) if cfg.weighted_loss else None)
    
    def mock_image_logging(*args, **kwargs):
        pass
    original_run = wandb.run
    wandb.run = None
    
    for combo in combinations:
        print(f"Evaluating combination: {combo}")
        dataset.lab_results_selection = combo
        
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=8,
            pin_memory=True,
            collate_fn=dataset.collate_fn,
        )
        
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
        )
        print(metrics)
        auc_val = metrics.get(f'{cfg.data.task} AUC', 0)
        print(f"AUC for {combo}: {auc_val:.6f}")
        row_result = {'combination': ", ".join(combo)}
        row_result[cfg.data.task] =  auc_val
            
        results.append(row_result)
        
    wandb.run = original_run
    
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(model_dir, f"{setting.value}_eval_results.csv"), index=False)
    
    # Interactive Plotly Table
    import plotly.graph_objects as go
    fig_table = go.Figure(data=[go.Table(
        header=dict(values=list(df.columns),
                    fill_color='paleturquoise',
                    align='left'),
        cells=dict(values=[df[col] for col in df.columns],
                   fill_color='lavender',
                   align='left'))
    ])
    table_path = os.path.join(model_dir, f'{setting.value}_interactive_table.html')
    fig_table.write_html(table_path)
    
    # Upset Plots per task
    memberships = [c.split(", ") for c in df['combination']]
    plot_paths = {}
    
    task =cfg.data.task
    df_upset = pd.DataFrame({'auc': df[task]})
    upset_data = from_memberships(memberships, data=df_upset)
        
    import numpy as np
    fig = plt.figure(figsize=(10, 6))
    upset = UpSet(upset_data, sum_over='auc', sort_by='degree', show_counts='%0.3f')
    axes = upset.plot(fig=fig)
        
    # Clear bars and plot lines + points
    ax = axes['intersections']
    ax.cla()
        
    vals = upset.intersections.values
    x = np.arange(len(vals))
    ax.plot(x, vals, marker='o', linestyle='-', color='b')
    ax.set_ylabel('AUC')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
        
    # Add labels
    y_range = max(vals) - min(vals) if max(vals) != min(vals) else 1
    for i, val in enumerate(vals):
        ax.text(i, val + y_range * 0.02, f'{val:.3f}', ha='center', va='bottom', fontsize=6)

    plt.title(f'AUC for {task} across Lab Test Combinations', pad=5)
        
    safe_task_name = task.replace(" ", "_").replace("-", "_")
    plot_path = os.path.join(model_dir, f'{setting.value}_{safe_task_name}_upset_plot.png')
    plt.savefig(plot_path)
    plt.close(fig)
    plot_paths[task] = plot_path
        
    print(f"Saved interactive table to {table_path} and UpSet plots in: {list(plot_paths.keys())}")
    return plot_paths

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=str, help="Directory containing the model checkpoint")
    parser.add_argument("--dataset", type=str, choices=[d.value for d in TrainDatasets], default=TrainDatasets.MIMIC.value, help="Dataset to evaluate on")
    parser.add_argument("--setting", type=str, choices=[s.value for s in TrainSetting], default=TrainSetting.TEST.value, help="Setting to evaluate on")
    parser.add_argument("--wandb_run", type=str, default=None, help="W&B run ID or link to resume and log the evaluation plots.")
    args = parser.parse_args()
    
    if args.wandb_run:
        run_id = args.wandb_run.split("/")[-1]
        wandb.init(project="non-invasive-stenosis-cls-non_invasive_fusion", id=run_id, resume="must")
        
    dataset_type = TrainDatasets(args.dataset)
    setting = TrainSetting(args.setting)
    plot_paths = evaluate_combinations(args.model_dir, setting=setting, dataset_type=dataset_type)
    
    if wandb.run is not None:
        for task, plot_path in plot_paths.items():
            safe_task_name = task.replace(" ", "_").replace("-", "_")
            wandb.log({f"UpSet Plots {setting.value.capitalize()}/{safe_task_name}": wandb.Image(plot_path)})
        wandb.finish()

if __name__ == '__main__':
    main()
