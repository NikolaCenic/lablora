import torch
import numpy as np
import random
from typing import List
import torch.optim as optim
from torch.utils.data import DataLoader
from non_invasive_fusion.constants import TrainSetting, TrainDatasets, Optimizer, Scheduler, LabResultsSelection
from lab_results.constants import LabResultsEncoderType
from non_invasive_fusion.datasets.klinikum import KlinikumNonInvasiveDataset
from non_invasive_fusion.datasets.mimic import MIMICNonInvasiveDataset

from omegaconf import DictConfig
import wandb
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from torch import nn as nn
import logging
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

def plot_ecgs(ecg_batch, log_prefix, step, max_samples):
    """
    Logs up to max_samples ECGs to wandb as images.
    """
    if wandb.run is None:
        return
    
    ecg_batch = ecg_batch.detach().cpu().numpy()
    num_samples = min(ecg_batch.shape[0], max_samples)
    
    images = []
    for i in range(num_samples):
        fig, ax = plt.subplots(figsize=(10, 8))
        ecg_signal = ecg_batch[i]
        
        # Determine shape to plot
        if ecg_signal.ndim == 1:
            # Reshape 1D signal to [12, -1] (e.g., 6000 -> 12, 500)
            ecg_signal = ecg_signal.reshape(12, -1)
            for lead_idx in range(ecg_signal.shape[0]):
                ax.plot(ecg_signal[lead_idx] + lead_idx * -10, color='blue') # offset for visibility
        elif ecg_signal.ndim == 2:
            # Assumes [leads, length]
            for lead_idx in range(ecg_signal.shape[0]):
                ax.plot(ecg_signal[lead_idx] + lead_idx * -10, color='blue') # offset for visibility
        elif ecg_signal.ndim == 3 and ecg_signal.shape[0] == 1:
            # Assumes [1, leads, length]
            ecg_signal = ecg_signal[0]
            for lead_idx in range(ecg_signal.shape[0]):
                ax.plot(ecg_signal[lead_idx] + lead_idx * -10, color='blue')
        
        ax.set_title(f"ECG {i}")
        ax.set_xlabel("Time")
        ax.set_ylabel("Amplitude")
        plt.tight_layout()
        images.append(wandb.Image(fig))
        plt.close(fig)
        
    wandb.log({f"{log_prefix}/ECG_Samples": images, "iteration": step}, commit=False)

def plot_lora_norms(A, B, log_prefix, step):
    """
    Plots the global norm of A, B and B*A for each sample in a batch.
    A: [B, L, M, R, d] (Down-projection, random init)
    B: [B, L, M, d, R] (Up-projection, zero init)
    """
    if wandb.run is None:
        return

    bs = A.shape[0]
    
    # Cast to float32 to avoid mixed precision errors during plotting
    A = A.float()
    B = B.float()
    
    # Compute global norms per sample
    # A_norm: [B] (Average L2 norm of rank vectors in A)
    A_norm = torch.linalg.norm(A, dim=-1).mean(dim=(1, 2, 3)).detach().cpu().numpy()
    # B_norm: [B] (Average L2 norm of rank vectors in B)
    B_norm = torch.linalg.norm(B, dim=-2).mean(dim=(1, 2, 3)).detach().cpu().numpy()
    
    # For B*A, we need to compute it per layer and adapter, then take the norm
    # B: [B, L, M, d, R], A: [B, L, M, R, d] -> BA: [B, L, M, d, d]
    BA = torch.matmul(B, A)
    BA_norm = torch.linalg.norm(BA, dim=(-2, -1)).mean(dim=(1, 2)).detach().cpu().numpy()
    
    # Compute sums per sample
    A_sum = A.flatten(1).sum(dim=1).detach().cpu().numpy()
    B_sum = B.flatten(1).sum(dim=1).detach().cpu().numpy()
    BA_sum = BA.flatten(1).sum(dim=1).detach().cpu().numpy()
    
    samples = [f"Sample {i}" for i in range(bs)]
    
    df_norms = pd.DataFrame({
        'Sample': samples * 3,
        'Norm Value': np.concatenate([A_norm, B_norm, BA_norm]),
        'Type': ['Norm A'] * bs + ['Norm B'] * bs + ['Norm B*A'] * bs
    })
    
    fig_norms = px.bar(df_norms, x='Sample', y='Norm Value', color='Type', barmode='group',
                 title=f"{log_prefix} LoRA Global Norms per Sample")

    df_sums = pd.DataFrame({
        'Sample': samples * 3,
        'Sum Value': np.concatenate([A_sum, B_sum, BA_sum]),
        'Type': ['Sum A'] * bs + ['Sum B'] * bs + ['Sum B*A'] * bs
    })
    
    fig_sums = px.bar(df_sums, x='Sample', y='Sum Value', color='Type', barmode='group',
                 title=f"{log_prefix} LoRA Global Sums per Sample")
    
    wandb.log({
        f"{log_prefix}/LoRA_Norms_Plot": wandb.Plotly(fig_norms),
        f"{log_prefix}/Mean_Norm_A": A_norm.mean(),
        f"{log_prefix}/Mean_Norm_B": B_norm.mean(),
        f"{log_prefix}/Mean_Norm_BA": BA_norm.mean(),
        "iteration": step
    })

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Embedding):
        nn.init.trunc_normal_(m.weight, std=0.02)

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Seed set to {seed}")


def create_optimizer(model: torch.nn.Module, config: DictConfig, steps: int):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizers = {Optimizer.ADAMW:optim.AdamW}
    optimizer = optimizers[config.optim.type](
        params, lr=config.optim.lr, weight_decay=config.optim.weight_decay, fused=True if torch.cuda.is_available() else False
    )
    logger.info(f"Optimizer {config.optim.type} LR: {config.optim.lr} WD: {config.optim.weight_decay}")
    
    if config.optim.scheduler == Scheduler.WARMUP_COSINE:
        warmup_pct = getattr(config.optim, 'warmup_pct', 0.3)
        warmup_steps = int(warmup_pct * steps)
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, steps - warmup_steps))
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        lr_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        raise ValueError(f"Only WARMUP_COSINE scheduler is supported, got: {config.optim.scheduler}")

    return optimizer, lr_scheduler


def log_pie(dataset, name):
    if wandb.run is not None:

        for condition, balance in dataset.get_dataset_balance():
            labels = list(balance.keys())
            counts = list(balance.values())

            fig = px.pie(
                names=labels, values=counts, title=f"{name.title()} Dataset Balance"
            )
            wandb.log({f"dataset_balance/{condition}-{name}": wandb.Plotly(fig)})

def log_lab_counts(dataset, name):
    if wandb.run is not None:
        import collections
        import pandas as pd
        counts = [len(s.get('lab_results', [])) for s in dataset.samples]
        count_dict = collections.Counter(counts)
        
        total = len(counts)
        data = []
        for num_tests, count in count_dict.items():
            pct = (count / total) * 100 if total > 0 else 0
            text = f"{pct:.1f}% ({count})"
            data.append({
                'Number of Lab Tests': str(num_tests),
                'Count': count,
                'Percentage': pct,
                'Text': text
            })
            
        df = pd.DataFrame(data)
        if not df.empty:
            df = df.sort_values(by='Number of Lab Tests')
            fig = px.bar(df, x='Number of Lab Tests', y='Count', text='Text', 
                         title=f"{name.title()} Set: Number of Lab Tests Available")
            fig.update_traces(textposition='outside')
            wandb.log({f"lab_tests_counts/{name}": wandb.Plotly(fig)})


def create_loaders(cfg, fold=0):
    g = torch.Generator()
    g.manual_seed(cfg.seed)

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    if cfg.data.source == TrainDatasets.MIMIC:
        if cfg.train:
            train_dataset = MIMICNonInvasiveDataset(
                ecg_encoder_type=cfg.ecg_encoder.encoder_type,
                task=cfg.data.task,
                setting=TrainSetting.TRAIN,
                num_of_samples=cfg.data.num_of_samples,
                ecg_seconds=cfg.ecg_encoder.seconds,
                lab_results_selection=cfg.data.lab_results_selection,
                require_all_tests=cfg.data.require_all_tests,
                use_lab_tests=cfg.data.use_lab_tests,
                relevant_lab_results=cfg.data.relevant_lab_results,
            )

            val_dataset = MIMICNonInvasiveDataset(
                ecg_encoder_type=cfg.ecg_encoder.encoder_type,
                task=cfg.data.task,
                setting=TrainSetting.VAL,
                num_of_samples=cfg.data.num_of_samples,
                ecg_seconds=cfg.ecg_encoder.seconds,
                lab_results_selection=cfg.data.lab_results_selection,
                require_all_tests=True,
                use_lab_tests=cfg.data.use_lab_tests,
                relevant_lab_results=cfg.data.relevant_lab_results,
            )

        if cfg.test:
            test_dataset = MIMICNonInvasiveDataset(
                ecg_encoder_type=cfg.ecg_encoder.encoder_type,
                task=cfg.data.task,
                setting=TrainSetting.TEST,
                num_of_samples=cfg.data.num_of_samples,
                ecg_seconds=cfg.ecg_encoder.seconds,
                lab_results_selection=cfg.data.lab_results_selection,
                require_all_tests=True,
                use_lab_tests=cfg.data.use_lab_tests,
                relevant_lab_results=cfg.data.relevant_lab_results,
            )
        

    else:
        if cfg.train:
            train_dataset = KlinikumNonInvasiveDataset(
                task=cfg.data.task,
                setting=TrainSetting.TRAIN,
                num_of_samples=cfg.data.num_of_samples,
                ecg_seconds=cfg.ecg_encoder.seconds,
                severity=cfg.data.severity,
                lab_results_selection=cfg.data.lab_results_selection,
                use_lab_tests=cfg.data.use_lab_tests,
                relevant_lab_results=cfg.data.relevant_lab_results,
                require_all_tests=False,
                fold=fold,
            )

            val_dataset = KlinikumNonInvasiveDataset(
                task=cfg.data.task,
                setting=TrainSetting.VAL,
                num_of_samples=cfg.data.num_of_samples,
                ecg_seconds=cfg.ecg_encoder.seconds,
                severity=cfg.data.severity,
                lab_results_selection=cfg.data.lab_results_selection,
                use_lab_tests=cfg.data.use_lab_tests,
                relevant_lab_results=cfg.data.relevant_lab_results,
                fold=fold,
                            
            )

        if cfg.test:
            test_dataset = KlinikumNonInvasiveDataset(
                task=cfg.data.task,
                setting=TrainSetting.TEST,
                num_of_samples=cfg.data.num_of_samples,
                ecg_seconds=cfg.ecg_encoder.seconds,
                severity=cfg.data.severity,
                lab_results_selection=cfg.data.lab_results_selection,
                use_lab_tests=cfg.data.use_lab_tests,
                relevant_lab_results=cfg.data.relevant_lab_results,
                fold=fold,
                            
            )

    if cfg.train:
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=cfg.workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
            collate_fn=train_dataset.collate_fn,
            worker_init_fn=seed_worker,
            generator=g,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=cfg.workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
            collate_fn=val_dataset.collate_fn,
        )
        prefix = f"Fold_{fold}_" if getattr(cfg.data, 'source', None) == TrainDatasets.KLINIKUM else ""
        log_pie(train_dataset, f"{prefix}train")
        log_pie(val_dataset, f"{prefix}val")
        log_lab_counts(train_dataset, f"{prefix}train")
        log_lab_counts(val_dataset, f"{prefix}val")

    else:
        train_loader = None
        val_loader = None

    if cfg.test:
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=cfg.workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
            collate_fn=test_dataset.collate_fn,
        )
        prefix = f"Fold_{fold}_" if getattr(cfg.data, 'source', None) == TrainDatasets.KLINIKUM else ""
        log_pie(test_dataset, f"{prefix}test")
        log_lab_counts(test_dataset, f"{prefix}test")

    return train_loader, val_loader, test_loader
