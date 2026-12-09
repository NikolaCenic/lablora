#!/bin/bash

# GPUs 0-2 for Task 1 (All-cause Mortality-1 years), model 5 (lablora_continual) for 1, 2, and 3 tests
CUDA_VISIBLE_DEVICES=0 python eval_subsets.py --task_idx 1 --test_num 1 --model_idx 5 &
CUDA_VISIBLE_DEVICES=1 python eval_subsets.py --task_idx 1 --test_num 2 --model_idx 5 &
CUDA_VISIBLE_DEVICES=2 python eval_subsets.py --task_idx 1 --test_num 3 --model_idx 5 &

wait
echo "Lablora continual jobs for all cause mortality finished!"