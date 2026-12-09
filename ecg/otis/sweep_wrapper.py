import argparse
import subprocess
import os
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_id', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args, unknown = parser.parse_known_args()

    # Base data path
    base_data = "/home/nikolac/stenosis-classification/stenosis_classification/otis/ecg_data/stenosis/ecg_otis/"
    
    # Common arguments
    common_args = [
        "python", "main_finetune.py",
        "--batch_size", "100",
        "--accum_iter", "4",
        "--epochs", "70",
        "--time_steps", "1500",
        "--patch_width", "24",
        "--test",
        "--wandb",
        "--seed", str(args.seed)
    ]

    # Configuration mapping
    configs = [
        # Run 0: zssqq5yt
        {
            "lr": "0.001",
            "blr": "0.001",
            "leads": "1",
            "finetune": "OTiS/otis_base.pth",
            "layer_decay": "0.75",
            "smoothing": "0.1",
            "input_variates": "1",
            "data_path": base_data + "train_single_lead_data.pt",
            "val_data_path": base_data + "val_single_lead_data.pt",
            "test_data_path": base_data + "test_single_lead_data.pt",
            "labels_path": base_data + "train_labels.pt",
            "val_labels_path": base_data + "val_labels.pt",
            "test_labels_path": base_data + "test_labels.pt",
        },
        # Run 1: p4qoheru
        {
            "lr": "0.001",
            "blr": "0.001",
            "leads": "12",
            "finetune": "OTiS/otis_base.pth",
            "layer_decay": "0.5",
            "smoothing": "0.1",
            "input_variates": "12",
            "data_path": base_data + "train_data.pt",
            "val_data_path": base_data + "val_data.pt",
            "test_data_path": base_data + "test_data.pt",
            "labels_path": base_data + "train_labels.pt",
            "val_labels_path": base_data + "val_labels.pt",
            "test_labels_path": base_data + "test_labels.pt",
        },
        # Run 2: oxv5za9z
        {
            "lr": "0.0003",
            "blr": "0.0003",
            "leads": "1",
            "finetune": "/home/nikolac/stenosis-classification/stenosis_classification/clip/clip-models/2026-08-06 13:36:12_jAeB_otis_MIL-CLIP_1/ecg_last.pt",
            "layer_decay": "1",
            "smoothing": "0.1",
            "input_variates": "1",
            "data_path": base_data + "train_single_lead_data.pt",
            "val_data_path": base_data + "val_single_lead_data.pt",
            "test_data_path": base_data + "test_single_lead_data.pt",
            "labels_path": base_data + "train_labels.pt",
            "val_labels_path": base_data + "val_labels.pt",
            "test_labels_path": base_data + "test_labels.pt",
        },
        # Run 3: 9x7whspj
        {
            "lr": "0.0003",
            "blr": "0.0003",
            "leads": "12",
            "finetune": "/home/nikolac/stenosis-classification/stenosis_classification/clip/clip-models/2026-08-06 13:36:12_jAeB_otis_MIL-CLIP_1/ecg_last.pt",
            "layer_decay": "1",
            "smoothing": "0",
            "input_variates": "12",
            "data_path": base_data + "train_data.pt",
            "val_data_path": base_data + "val_data.pt",
            "test_data_path": base_data + "test_data.pt",
            "labels_path": base_data + "train_labels.pt",
            "val_labels_path": base_data + "val_labels.pt",
            "test_labels_path": base_data + "test_labels.pt",
        }
    ]

    if args.config_id < 0 or args.config_id >= len(configs):
        print(f"Invalid config_id: {args.config_id}")
        sys.exit(1)

    selected_config = configs[args.config_id]
    
    cmd = common_args.copy()
    for k, v in selected_config.items():
        cmd.extend([f"--{k}", v])
    
    # Append any unknown arguments
    cmd.extend(unknown)

    print(f"Running command: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
