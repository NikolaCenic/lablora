#!/bin/bash

for model_idx in {0..5}; do
    echo "==============================================="
    echo "Running model index $model_idx (out of 5)..."
    echo "==============================================="
    
    # GPUs 0-3 for Task 0 (In-hospital Mortality)
    CUDA_VISIBLE_DEVICES=0 python eval_subsets.py --task_idx 0 --test_num 1 --model_idx $model_idx &
    CUDA_VISIBLE_DEVICES=1 python eval_subsets.py --task_idx 0 --test_num 2 --model_idx $model_idx &
    CUDA_VISIBLE_DEVICES=2 python eval_subsets.py --task_idx 0 --test_num 3 --model_idx $model_idx &
    CUDA_VISIBLE_DEVICES=3 python eval_subsets.py --task_idx 0 --test_num 4 --model_idx $model_idx &

    # GPUs 4-7 for Task 1 (All-cause Mortality-1 years)
    CUDA_VISIBLE_DEVICES=4 python eval_subsets.py --task_idx 1 --test_num 1 --model_idx $model_idx &
    CUDA_VISIBLE_DEVICES=5 python eval_subsets.py --task_idx 1 --test_num 2 --model_idx $model_idx &
    CUDA_VISIBLE_DEVICES=6 python eval_subsets.py --task_idx 1 --test_num 3 --model_idx $model_idx &
    CUDA_VISIBLE_DEVICES=7 python eval_subsets.py --task_idx 1 --test_num 4 --model_idx $model_idx &

    # Wait for the current batch of 8 jobs to finish
    wait
    echo "Finished model index $model_idx"
done

echo "All 48 jobs finished!"