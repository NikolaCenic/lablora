#!/bin/bash

# Configuration
seeds=(42 43 44)
configs=(0 1 2 3)
gpus=(0 1 6 7)

# Base directory
BASE_DIR="/home/nikolac/non-invasive-stenosis-cls"
OTIS_DIR="$BASE_DIR/ecg/otis"

# Ensure we are in the otis directory
cd "$OTIS_DIR" || { echo "Failed to cd to $OTIS_DIR"; exit 1; }

for i in "${!configs[@]}"; do
    config=${configs[$i]}
    gpu=${gpus[$i % ${#gpus[@]}]}
    session_name="otis-c${config}-seeds"
    
    # Construct the command
    # We source conda, activate the environment, set PYTHONPATH and other env vars
    # Then we run the sweep_wrapper for each seed sequentially on the assigned GPU
    
    cmd="source ~/anaconda3/etc/profile.d/conda.sh && conda activate stenosis && \
export PYTHONPATH='$BASE_DIR:$OTIS_DIR' && \
export HF_TOKEN='<YOUR_HF_TOKEN>' && \
export CUBLAS_WORKSPACE_CONFIG=:4096:8"

    for seed in "${seeds[@]}"; do
        # We use 'python sweep_wrapper.py' because we are in the OTIS_DIR
        cmd="$cmd && CUDA_VISIBLE_DEVICES=${gpu} python sweep_wrapper.py --config_id ${config} --seed ${seed} --wandb_project otis --wandb_entity nikolacenic"
    done

    echo "Launching config ${config} for seeds ${seeds[*]} on GPU ${gpu} in tmux session ${session_name}"
    
    # Start the tmux session
    tmux new-session -d -s "$session_name" "bash -c \"$cmd\""
done

echo ""
echo "All 4 configs (3 seeds each) have been launched in separate tmux sessions."
echo "Each config is running sequentially on its assigned GPU."
echo "Use 'tmux ls' to see the active sessions."
echo "Use 'tmux attach -t otis-c<ID>-seeds' to monitor a specific run."
