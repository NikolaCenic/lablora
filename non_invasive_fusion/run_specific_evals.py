import os
import sys

from eval_shared_head import evaluate_model_5_folds, write_results
from non_invasive_fusion.constants import LabResultsSelection

tasks = ['Stenosis']
experiments = [
    # 1. concat fuser troponin on 25,90 25,70 50,90
    {'model_type': 'concat_fuser_lora', 'test_name': 'Troponin', 'thresholds': [(25, 90), (25, 70), (50, 90)], 'prefix': 'SINGLE_TEST'},
    
    # 2. jointly trained concat fuser on 25,90 50,90 70,70
    {'model_type': 'concat_fuser_lora', 'test_name': 'All', 'thresholds': [(25, 90), (50, 90), (70, 70)], 'prefix': 'ALL_TESTS'},
    
    # 3. creatinine concat fuser on 25, 90
    {'model_type': 'concat_fuser_lora', 'test_name': 'Creatinine', 'thresholds': [(25, 90)], 'prefix': 'SINGLE_TEST'},
]

print("Starting custom evaluations...")
results = []
for task in tasks:
    for exp in experiments:
        for threshold in exp['thresholds']:
            model_type = exp['model_type']
            test_name = exp['test_name']
            prefix = exp['prefix']
            
            print(f"\n--- Running {model_type} trained on {test_name} for threshold {threshold} ---")
            try:
                metrics = evaluate_model_5_folds(
                    model_type=model_type,
                    task=task,
                    model_lab_test=test_name,
                    eval_lab_results_selection=LabResultsSelection.ALL if test_name == 'All' else [test_name],
                    threshold=threshold,
                    run_name_prefix=prefix
                )
                if metrics:
                    row = {
                        'Evaluation Type': 'All Tests' if test_name == 'All' else 'Single Test',
                        'Task': task,
                        'Model Trained On': test_name,
                        'Evaluated On': test_name,
                        'Model Type': model_type,
                    }
                    row.update(metrics)
                    results.append(row)
            except Exception as e:
                print(f"Error evaluating {model_type} {test_name} {threshold}: {e}")

write_results(results)
print("Finished custom evaluations.")
