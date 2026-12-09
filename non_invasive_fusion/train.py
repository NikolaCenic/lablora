import os
import wandb
from datetime import datetime
import hydra
from omegaconf import DictConfig, OmegaConf, ListConfig
import random
import string
import torch
import numpy as np
from torch.cuda.amp import GradScaler
from torch.amp import autocast

from ignite.handlers.checkpoint import ModelCheckpoint
from hydra.core.config_store import ConfigStore
from tqdm import tqdm
import glob
import shutil
from ecg.constants import ECGEncoderType, HUBERT_MODELS, ECGCheckpoint
from non_invasive_fusion.utils import set_seed, create_optimizer, create_loaders, plot_lora_norms, plot_ecgs
from non_invasive_fusion.models import ConcatFuserLora, ConcatFuser, HypernetConcatFuser,HypernetFuser, ECGWithLora
from non_invasive_fusion.loss import BCELogits
from non_invasive_fusion.config_dataclass import TrainConfig
from non_invasive_fusion.metrics import METRICS
from non_invasive_fusion.constants import TrainSetting,RELEVANT_LAB_TEST, TrainDatasets,Approach, MergeAdapters

import logging


cs = ConfigStore.instance()
cs.store(name="base_config", node=TrainConfig)


def load_and_freeze_head(model, cfg, device, fold):
    if cfg.approach != Approach.ECG_LORA:
        from non_invasive_fusion.eval_shared_head import get_pt_file
        
        # Explicit dictionary mapping tasks to their pre-trained head paths
        head_paths = {
            'In-hospital Mortality': '11_19_16:01:02-kunl-MIMIC-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier',
            'All-cause Mortality-1 years': '11_19_16:01:03-wszz-MIMIC-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier',
            'Myocardial Infarction': '11_19_16:01:03-vjgv-MIMIC-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier',
            'Congestive Heart Failure': '11_19_16:01:04-ywwt-MIMIC-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier',
            'Periphral Vascular Disease': '11_19_17:58:40-julq-MIMIC-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier',
            ECGCheckpoint.DEFAULT:{'Stenosis':{
                        '[0, 70]':'11_29_13:34:46-yfhy-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_0-70',
                        '[0, 90]':'11_29_13:34:46-jhjt-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_0-90',
                        '[0, 100]':'11_29_13:34:46-bdau-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_0-100',
                        '[25, 70]':'11_29_13:34:47-cmve-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-70',
                        '[25, 90]':'11_27_23:21:16-mbqm-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-90',
                        '[25, 100]':'11_29_13:34:47-uris-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-100',
                        '[50, 70]': '11_27_23:21:17-abku-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_50-70',                        
                        '[50, 90]':'11_27_23:21:17-nljf-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_50-90',                                       
                        '[50, 100]':'11_29_13:34:47-kono-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_50-100',
                        '[70, 70]':'11_29_13:34:47-rgia-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_70-70'}},
            ECGCheckpoint.STENOSIS:{'Stenosis':{
                        '[0, 50]':'12_05_05:19:50-sicv-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_0-50',
                        '[0, 70]':'12_02_10:32:17-tdyn-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_0-70',
                        '[0, 90]':'12_02_10:32:16-atok-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_0-90',
                        '[0, 100]':'12_02_10:32:17-whpz-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_0-100',
                        '[25, 70]':'12_02_09:28:23-mjew-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-70',
                        '[25, 90]':'12_02_09:28:22-abdf-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-90',
                        '[25, 100]':'12_02_10:32:17-zabf-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-100',
                        '[50, 70]': '',        
                        '[25, 50]' :'12_05_16:21:38-lybk-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_25-50',              
                        '[50, 50]' :'12_05_02:06:29-jrcu-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_50-50',              
                        '[50, 90]':'12_02_09:28:23-fwia-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_50-90',                                       
                        '[50, 100]':'',
                        '[70, 70]':'12_02_09:28:23-jzgn-KLINIKUM-Approach.ECG_LORA-ECGEncoderType.OTIS_V2_base_fourier_70-70'} }
        }
        runs_dir = '/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/non-invasive-training/'
        if cfg.data.task and cfg.data.task.lower() == 'stenosis':
            cls_head_path = os.path.join(runs_dir, head_paths[cfg.ecg_encoder.checkpoint]['Stenosis'][str(cfg.data.severity)], f'fold_{fold}')
        else:
            task_path = head_paths.get(cfg.data.task)
            cls_head_path = os.path.join(runs_dir, task_path) if task_path else None
        
        if cls_head_path is None:
            raise ValueError(f"No pre-trained head path available for task: {cfg.data.task}")
            
        pt_file = get_pt_file(cls_head_path)
        ckpt = torch.load(pt_file, map_location=device)
        state_dict = ckpt["model"] if "model" in ckpt else ckpt
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
            if "model" in state_dict:
                state_dict = state_dict["model"]
                
        def load_submodule(submodule, prefix):
            sub_sd = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
            if not sub_sd:
                prefix_pl = 'model.' + prefix
                sub_sd = {k[len(prefix_pl):]: v for k, v in state_dict.items() if k.startswith(prefix_pl)}
            # Handle potential '_orig_mod' wrapper prefix
            if not sub_sd:
                prefix_orig = '_orig_mod.' + prefix
                sub_sd = {k[len(prefix_orig):]: v for k, v in state_dict.items() if k.startswith(prefix_orig)}
            if sub_sd:
                submodule.load_state_dict(sub_sd, strict=True)
                print(f"Successfully loaded {len(sub_sd)} keys for '{prefix}' from {cls_head_path}")
            else:
                print(f"Warning: No weights found for '{prefix}' in {cls_head_path}")

        if getattr(cfg, 'load_ecg_lora', False):
            load_submodule(model.classifiers, 'classifiers.')
            load_submodule(model.ecg_projector, 'ecg_projector.')
            
            for param in model.classifiers.parameters():
                param.requires_grad = False
            for param in model.ecg_projector.parameters():
                param.requires_grad = False
            print("Loaded and froze classification head and ecg_projector weights from ECG_LORA!")
        else:
            print("Did not load ECG_LORA checkpoint. Classification head and ecg_projector remain randomly initialized and unfrozen.")

def prepare_batch(batch, device):
    def to_device(x):
        return x.to(device, non_blocking=True)
    
    batch['ecg'] = to_device(batch['ecg'])
    batch['targets'] = to_device(batch['targets'])
    batch['lab_results']['values'] = to_device(batch['lab_results']['values'])
    batch['lab_results']['test_idxs'] = to_device(batch['lab_results']['test_idxs'])
            
    return batch

def image_logging(batch, out, log_prefix, cfg, step):
    ecg = batch["ecg"]
    lab_results = batch.get("lab_results")
    
    plot_ecgs(ecg, log_prefix, step, max_samples=4)
    
    if "A" in out and "B" in out:
        plot_lora_norms(out["A"], out["B"], log_prefix, step)
    
def train_epoch(
    epoch,
    model,
    loader,
    optim,
    criterion,
    scaler,
    device,
    prepare_batch,
    image_log_func,
    grad_accumulation,
    log_prefix,
    metrics,
    cfg,
    total_update_steps,
    store_keys=[],
    val_loader=None,
    val_metrics_list=None,
    checkpointer=None,

    lr_scheduler=None,
    verbose=True,
    val_log_prefix="Valid"
):
    model.train()
    epoch_loss = 0
    store = {k: [] for k in store_keys}
    optim.zero_grad(set_to_none=True)
    update_step = 0
    for batch_ind, batch in tqdm(
        enumerate(loader), total=len(loader), desc=f"{log_prefix} epoch {epoch}"
    ):
        if epoch == 0 and batch_ind == 0 and verbose:
            print(f'Train ECG Shape: {batch["ecg"].shape} Labs: {batch.get("lab_results")}')
        batch = prepare_batch(batch, device)
        
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and torch.isnan(v).any():
                print(f"\nNaN detected in input tensor '{k}' at epoch {epoch}, batch {batch_ind}")
                
        with autocast(device_type="cuda"):
            out = model(batch)
        loss, task_losses = criterion(out)
        
        # Add regularization penalty for the generated LoRA matrices
        if cfg.optim.lora_reg_weight > 0 and "A" in out and "B" in out:
            # We penalize the mean Frobenius norm of the generated matrices across the batch
            a_penalty = torch.norm(out["A"].flatten(1), p='fro', dim=1).mean()
            b_penalty = torch.norm(out["B"].flatten(1), p='fro', dim=1).mean()
            reg_loss = cfg.optim.lora_reg_weight * (a_penalty + b_penalty)
            loss = loss + reg_loss
            task_losses["LoRA_Reg_Loss"] = reg_loss.item()
        
        if torch.isnan(loss):
            print(f"\nNaN loss detected at epoch {epoch}, batch {batch_ind}")
            print('------------------------------------------------')
        
        loss_accumulated = loss / grad_accumulation
        scaler.scale(loss_accumulated).backward()
        
        train_loss = loss.item()
        epoch_loss += train_loss

        for k in store_keys:
            if k in out and isinstance(out[k], torch.Tensor):
                store[k].append(out[k].detach().cpu())

        if (batch_ind + 1) % grad_accumulation == 0 or (batch_ind + 1) == len(loader):
            scaler.unscale_(optim) 
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.optim.grad_clip)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            
            update_step += 1
            global_step = epoch * total_update_steps + update_step
            if wandb.run is not None:
                log_dict = {
                    f"{log_prefix}/Loss": train_loss,
                    f"{log_prefix}/iteration": global_step,
                    f"{log_prefix}/grad_norm": grad_norm.item()
                }
                log_dict.update({f"{log_prefix}/{k}": v for k, v in task_losses.items()})
                
                if "A" in out and "B" in out:
                    A = out["A"].detach().float()
                    B = out["B"].detach().float()
                    A_norm = torch.linalg.norm(A, dim=-1).mean().item()
                    B_norm = torch.linalg.norm(B, dim=-2).mean().item()
                    BA = torch.matmul(B, A)
                    BA_norm = torch.linalg.norm(BA, dim=(-2, -1)).mean().item()
                    
                    log_dict[f"{log_prefix}/Mean_Norm_A"] = A_norm
                    log_dict[f"{log_prefix}/Mean_Norm_B"] = B_norm
                    log_dict[f"{log_prefix}/Mean_Norm_BA"] = BA_norm
                    
                wandb.log(log_dict)

            is_eval_step = cfg.eval_iterations and update_step % cfg.eval_iterations == 0
            is_last_step = (batch_ind + 1) == len(loader)
            if is_eval_step or is_last_step:
                if val_loader is not None and val_metrics_list is not None and checkpointer is not None:
                    val_metrics = eval_epoch(
                        epoch=epoch,
                        model=model,
                        loader=val_loader,
                        criterion=criterion,
                        device=device,
                        prepare_batch=prepare_batch,
                        image_log_func=image_log_func,
                        log_prefix=val_log_prefix,
                        store_keys=["logits", "targets"],
                        metrics=val_metrics_list,
                        cfg=cfg,
                        global_step=global_step
                    )
                    val_metrics["iteration"] = global_step
                    val_metrics["update_step"] = update_step
                    checkpointer(val_metrics, {"model": model})
                    if lr_scheduler is not None:
                        lr_scheduler.step()
                    if wandb.run is not None:
                        wandb.log({f"{log_prefix}/lr": optim.param_groups[0]["lr"], f"{log_prefix}/iteration": global_step})
                    model.train()

        if wandb.run is not None and batch_ind % 200==0:
            global_step = epoch * total_update_steps + update_step # Recalculate if not in update block
            image_log_func(batch, out, log_prefix, cfg, global_step)

    for k, v in store.items():
        store[k] = torch.cat(v)
        
  
    metric_scores = {}
    for m in metrics:
        metric_scores[f'{cfg.data.task} {m.__name__}'] = m(store, 0)
            
    if wandb.run is not None:
        
        wandb.log({
                f"{log_prefix}/lr": optim.param_groups[0]["lr"],
                f"{log_prefix}/epoch":epoch,
                f"{log_prefix}/trainable_params": model.count_params()/1_000_000,
                **{f"{log_prefix}/{k}": v for k, v in metric_scores.items()}
            })
    
    torch.cuda.empty_cache()
    return metric_scores


def eval_epoch(
    epoch,
    model,
    loader,
    criterion,
    device,
    prepare_batch,
    image_log_func,
    log_prefix,
    metrics,
    cfg,
    store_keys=[],
    global_step=None,
    verbose=True
):
    model.eval()
    epoch_loss = 0
    store = {k:[]for k in store_keys}
    for batch_ind, batch in tqdm(
        enumerate(loader), total=len(loader), desc=f"{log_prefix} epoch {epoch}"
    ):
        with torch.no_grad():
            if batch_ind == 0 and verbose:
                print(f'VALID ECG Shape: {batch["ecg"].shape} Labs: {batch.get("lab_results")}')
                    
            batch = prepare_batch(batch, device)
            with autocast(device_type="cuda"):
                out = model(batch)            
                loss, task_losses = criterion(out)
            valid_loss = loss.item()
            epoch_loss += valid_loss

            for k in store_keys:
                if k in out and isinstance(out[k], torch.Tensor):
                    store[k].append(out[k].detach().cpu())
            
            if wandb.run is not None:
                current_step = global_step if global_step is not None else epoch * len(loader) + batch_ind
                log_dict = {
                    #f"{log_prefix}/Loss": valid_loss,
                    f"{log_prefix}/iteration": current_step,
                }
                log_dict.update({f"{log_prefix}/{k}": v for k, v in task_losses.items()})
                wandb.log(log_dict)
            
                if batch_ind < 3:
                    image_log_func(batch, out, f"{log_prefix}", cfg, current_step)
    
    for k, v in store.items():
        store[k] = torch.cat(v)
    
    metric_scores = {}
    for m in metrics:
        metric_scores[f'{cfg.data.task} {m.__name__}'] = m(store, 0) 
    if wandb.run is not None:
        wandb.log({f"{log_prefix}/{k}": v for k, v in metric_scores.items()})
        
    torch.cuda.empty_cache()
    return metric_scores

def adapt_config(cfg):
    if not cfg.data.relevant_lab_results or cfg.data.relevant_lab_results == 'All':
        cfg.data.relevant_lab_results = RELEVANT_LAB_TEST
    elif isinstance(cfg.data.relevant_lab_results, (list, tuple)) or type(cfg.data.relevant_lab_results).__name__ == 'ListConfig':
        cfg.data.relevant_lab_results = {k: RELEVANT_LAB_TEST[k] for k in cfg.data.relevant_lab_results if k in RELEVANT_LAB_TEST}
    if cfg.data.source == TrainDatasets.KLINIKUM:
        cfg.data.task = 'Stenosis'
    ecg_encoder_type = cfg.ecg_encoder.encoder_type
    size = cfg.ecg_encoder.size
    if ecg_encoder_type == ECGEncoderType.OTIS_V2:
        embed_dim = 192
    else:
        embed_dim = HUBERT_MODELS[size]['embed_dim']
    cfg.embed_dim=embed_dim
    cfg.adapters.head_in_size = embed_dim
    
    if isinstance(cfg.adapters.layer_selection_strategy, str):
        cfg.adapters.layer_selection_strategy = cfg.adapters.layer_selection_strategy.lower()

    if isinstance(cfg.data.num_of_samples, str) and cfg.data.num_of_samples.endswith('%'):
        percentage = float(cfg.data.num_of_samples[:-1])
        cfg.epochs = int(cfg.epochs * (100.0 / percentage))
        print(f'-----  LOW DATA REGIME: EPOCH NUMBER ADJUSTED TO {cfg.epochs} -----')
        
    return cfg

@hydra.main(config_path=".", config_name="config.yaml", version_base="1.3")
def train(cfg: TrainConfig):
    logger = logging.getLogger(__name__)
    device = torch.device(cfg.device)
    run_id = "".join(random.choices(string.ascii_lowercase, k=4))
    timestamp = datetime.now().strftime("%m_%d_%H:%M:%S")
    run_name = f"{timestamp}-{run_id}-{cfg.data.source.value.upper()}-{cfg.approach}{('-'+cfg.suffix) if cfg.suffix is not None else '' }-{cfg.ecg_encoder.encoder_type}_{cfg.ecg_encoder.size}_{cfg.lab_results_encoder.encoder_type.value}{('_'+str(cfg.data.severity[0])+'-'+str(cfg.data.severity[1])) if cfg.data.source == TrainDatasets.KLINIKUM else ''}"
    model_dir = os.path.join("non-invasive-training", run_name)
    os.makedirs(model_dir, exist_ok=True)
    
    cfg = adapt_config(cfg)
    OmegaConf.save(cfg, os.path.join(model_dir, "config.yaml"))
        
    
    set_seed(cfg.seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    
    model_cls_dict = {Approach.ADAPTERS:HypernetFuser,
                      Approach.ADAPTERS_CONCAT_FUSER:HypernetConcatFuser,
                      Approach.CONCAT:ConcatFuser,
                      Approach.CONCAT_FUSER_LORA:ConcatFuserLora,
                      Approach.ECG_LORA:ECGWithLora}

        
    wandb.init(
        project="non-invasive-stenosis-cls-non_invasive_fusion",
        name=run_name,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    
    
    
    num_folds = cfg.data.num_folds if cfg.data.source == TrainDatasets.KLINIKUM else 1

    all_val_metrics = []
    all_test_metrics = []

    for fold in range(num_folds):
        if cfg.data.source == TrainDatasets.KLINIKUM:
            logger.info(f"--- Starting Fold {fold+1}/{num_folds} ---")
            
        loader, val_loader, test_loader= create_loaders(cfg, fold=fold)
        model = model_cls_dict[cfg.approach](cfg=cfg, num_tasks=1).to(device)
        
        load_and_freeze_head(model, cfg, device, fold)
            
        if fold == 0:
            wandb.log({"Train/trainable_params": model.count_params()/1_000_000})
            
        if getattr(cfg, 'compile', False):
            model = torch.compile(model)
            
        total_update_steps = (len(loader) + cfg.optim.grad_accumulation - 1) // cfg.optim.grad_accumulation
        if cfg.eval_iterations:
            val_per_epoch = total_update_steps // cfg.eval_iterations
            if total_update_steps % cfg.eval_iterations != 0:
                val_per_epoch += 1
        else:
            val_per_epoch = 1
        total_val_steps = val_per_epoch * cfg.epochs

        optimizer, lr_scheduler = create_optimizer(
            model, cfg, total_val_steps 
        )
        criterion = BCELogits(pos_weight=loader.dataset.pos_weights().to(device) if cfg.weighted_loss else None)
        scaler = GradScaler()

        fold_model_dir = os.path.join(model_dir, f"fold_{fold}") if cfg.data.source == TrainDatasets.KLINIKUM else model_dir
        os.makedirs(fold_model_dir, exist_ok=True)
        
        checkpointer = ModelCheckpoint(
            fold_model_dir,
            filename_prefix="last",
            score_function=lambda x: x["iteration"],
            score_name="iteration",
            n_saved=1,
        )

        log_prefix_train = f"Fold_{fold}_Train" if cfg.data.source == TrainDatasets.KLINIKUM else "Train"
        log_prefix_val = f"Fold_{fold}_Val" if cfg.data.source == TrainDatasets.KLINIKUM else "Val"
        log_prefix_test = f"Fold_{fold}_Test" if cfg.data.source == TrainDatasets.KLINIKUM else "Test"

        if cfg.train:
            for epoch in range(cfg.epochs):
                logger.info(f"Epoch: {epoch}")
                
                train_epoch(
                    epoch=epoch,
                    model=model,
                    loader=loader,
                    optim=optimizer,
                    criterion=criterion,
                    device=device,
                    scaler=scaler,
                    grad_accumulation=cfg.optim.grad_accumulation,
                    prepare_batch=prepare_batch,
                    image_log_func=image_logging,
                    log_prefix=log_prefix_train,
                    store_keys=["logits", "targets"],
                    metrics=METRICS,
                    cfg=cfg,
                    total_update_steps=total_update_steps,
                    val_loader=val_loader,
                    val_metrics_list=METRICS,
                    checkpointer=checkpointer,
                    lr_scheduler=lr_scheduler,
                    val_log_prefix=log_prefix_val
                )
            
            val_metrics = eval_epoch(
                epoch=cfg.epochs,
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                prepare_batch=prepare_batch,
                image_log_func=image_logging,
                log_prefix=log_prefix_val + "_Final",
                store_keys=["logits", "targets"],
                metrics=METRICS,
                cfg=cfg,
                global_step=cfg.epochs * total_update_steps
            )
            all_val_metrics.append(val_metrics)

        if cfg.test:
            test_metrics = eval_epoch(
                epoch=0,
                model=model,
                loader=test_loader,
                criterion=criterion,
                device=device,
                prepare_batch=prepare_batch,
                image_log_func=image_logging,
                log_prefix=log_prefix_test,
                store_keys=["logits", "targets"],
                metrics=METRICS,
                cfg=cfg,
                global_step=cfg.epochs * total_update_steps
            )
            all_test_metrics.append(test_metrics)
    
    if num_folds > 1 and wandb.run is not None:
        def log_aggregated(metrics_list, prefix):
            if not metrics_list: return
            keys = metrics_list[0].keys()
            for key in keys:
                values = [m[key] for m in metrics_list if key in m]
                if values:
                    mean_val = np.mean(values)
                    std_val = np.std(values)
                    wandb.log({f"{prefix}/{key}_mean": mean_val, f"{prefix}/{key}_std": std_val})
        
        log_aggregated(all_val_metrics, "Mean_Val")
        log_aggregated(all_test_metrics, "Mean_Test")

    if not glob.glob(os.path.join(model_dir, "**", "*.pt"), recursive=True):
        shutil.rmtree(model_dir, ignore_errors=True)
        logger.info(f"Removed empty model directory: {model_dir}")
        return

    if False and cfg.approach != Approach.ECG_LORA:
        from non_invasive_fusion.eval import evaluate_combinations
        for setting in [TrainSetting.VAL, TrainSetting.TEST]:
            plot_paths = evaluate_combinations(model_dir, setting, dataset_type=cfg.data.source)
            if wandb.run is not None:
                for task, plot_path in plot_paths.items():
                    safe_task_name = task.replace(" ", "_").replace("-", "_")
                    wandb.log({f"UpSet Plots {setting.value.capitalize()}/{safe_task_name}": wandb.Image(plot_path)})
     

if __name__ == "__main__":
    train()
