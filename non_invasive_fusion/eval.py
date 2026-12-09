import os
import glob
import argparse
import torch
from omegaconf import ListConfig
import warnings
from non_invasive_fusion.loss import BCELogits
from non_invasive_fusion.constants import TrainSetting, LabResultsSelection, Approach
from non_invasive_fusion.datasets.klinikum import KlinikumNonInvasiveDataset
from non_invasive_fusion.models import ConcatFuser, HypernetFuser, ECGWithLora, ConcatFuserLora, HypernetConcatFuser
from non_invasive_fusion.train import eval_epoch, prepare_batch
from non_invasive_fusion.metrics import METRICS
from non_invasive_fusion.config_dataclass import load_config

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
    
    model = model_cls_dict[cfg.approach](cfg=cfg, num_tasks=num_tasks).to(device)
    
    pt_files = glob.glob(os.path.join(model_dir, "*.pt"))
    if not pt_files:
        raise ValueError("No .pt files found in " + model_dir)
    pt_file = pt_files[0]
    ckpt = torch.load(pt_file, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        if "model" in state_dict:
            state_dict = state_dict["model"]
    
    # Fix potential key mismatches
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
            print(f"Skipping lab_results_pad_token due to size mismatch")
            del new_state_dict["lab_results_pad_token"]
    
    model.load_state_dict(new_state_dict, strict=True)
    print(f'Model loaded from {pt_file}')    
    model.eval()
    return model, cfg, device

def evaluate_single_model(model_dir, setting):
    model, cfg, device = load_model_from_dir(model_dir)
    
    print(f"Evaluating model on {setting.value} set...")
    dataset = KlinikumNonInvasiveDataset(
        task=cfg.data.task,
        setting=setting,
        ecg_seconds=cfg.ecg_encoder.seconds,
        lab_results_selection=cfg.data.relevant_lab_results,
        num_of_samples=cfg.data.num_of_samples,
        severity=cfg.data.severity,
        use_lab_tests=cfg.data.get('use_lab_tests', True)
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
    )
    
    print("\n--- Evaluation Results ---")
    for key, val in metrics.items():
        print(f"{key}: {val:.4f}")
    
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate a single trained model.")
    parser.add_argument("model_dir", type=str, help="Directory containing the model checkpoint (config.yaml and .pt file)")
    parser.add_argument("--setting", type=str, choices=[s.value for s in TrainSetting], default=TrainSetting.TEST.value, help="Setting to evaluate on (train, val, test)")
    
    args = parser.parse_args()
    setting = TrainSetting(args.setting)
    evaluate_single_model(args.model_dir, setting=setting)

if __name__ == '__main__':
    main()
