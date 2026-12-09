import pandas as pd
import os
import ast
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_test_counts(data_dir):
    """
    Plots the distribution of lab test counts per patient across splits.
    """
    splits = ['train', 'val', 'test']
    dfs = []
    for split in splits:
        path = os.path.join(data_dir, f'{split}.csv')
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['Split'] = split
            dfs.append(df)
    
    if not dfs:
        print("No data found.")
        return
    data = pd.concat(dfs, ignore_index=True)
    tests = ['Lactate', 'Troponin', 'Creatinine', 'Potassium']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, test in enumerate(tests):
        col_name = f'{test}_all'
        def get_count(x):
            if pd.isnull(x): return 0
            try:
                parsed = ast.literal_eval(x)
                return len(parsed) if isinstance(parsed, list) else 0
            except: return 0
            
        data[f'{test}_count'] = data[col_name].apply(get_count)
        
        ax = sns.histplot(data=data, x=f'{test}_count', hue='Split', hue_order=splits, stat='percent', common_norm=False, discrete=True, shrink=0.8, multiple='dodge', ax=axes[i])
        axes[i].set_title(f'Distribution of {test} Test Counts')
        axes[i].set_xlabel('Number of Tests per Patient')
        axes[i].set_ylabel('Percentage of Patients (%)')

        from matplotlib.ticker import MultipleLocator
        axes[i].xaxis.set_major_locator(MultipleLocator(1))
        
        # Limit x-axis to cover ~80% of the data
        p80 = data[f'{test}_count'].quantile(0.99)
        right_lim = max(1, p80) + 0.5
        axes[i].set_xlim(left=-0.5, right=right_lim)
        
    fig.suptitle('Number of lab tests captured +-24h around the ECG', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('temporal_lab_tests_distribution.png', dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    data_dir = '/opt/data/mimic/ecg-lab-test/splits'
    if os.path.exists(data_dir):
        plot_test_counts(data_dir)

