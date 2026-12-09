import wandb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from upsetplot import from_memberships, UpSet
import os
import warnings
warnings.filterwarnings('ignore') # ignore upsetplot warnings

# Configuration
ENTITY = "nikolacenic"
PROJECT = "non-invasive-stenosis-cls-non_invasive_fusion"

RUN_LINKS = {
    "Lora (No lab tests)": "https://forge.coreweave.com/wandb/nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/sweeps/up6i12j2/runs/oz1k5zj9?nw=nwusernikolacenic",
    #"CONCAT + LORA - NO TESTS": "https://forge.coreweave.com/wandb/nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/if6cle6s?nw=nwusernikolacenic",
    "Lora + Cocnat": "https://forge.coreweave.com/wandb/nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/sweeps/up6i12j2/runs/z5c7z42w?nw=nwusernikolacenic",
    "HyperLora":"https://forge.coreweave.com/wandb/nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/sweeps/up6i12j2/runs/2qv5bbpt?nw=nwusernikolacenic",
    #"CONCAT + HYPERLORA": "https://forge.coreweave.com/wandb/nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/sweeps/4kmr2k04/runs/0djz4dpy?nw=nwusernikolacenic"
}

TASKS = [
    #'Myocardial Infarction', 
    #'Congestive Heart Failure', 
    #'Periphral Vascular Disease', 
    'In-hospital Mortality', 
    #'All-cause Mortality-5 years'
]

def plot_stacked_upset(split_name, data_dict, output_path, memberships, n_combos):
    if not memberships:
        print(f"No memberships found to plot {split_name}.")
        return

    # Dynamically set height based on number of tasks
    # Base height for the UpSet matrix and headers + per-task height
    n_tasks = len(TASKS)
    fig_height = 4 + 4 * n_tasks
    fig = plt.figure(figsize=(24, fig_height))
    
    # Create dummy UpSet plot to construct the layout
    dummy_auc = [0] * n_combos
    upset_df = pd.DataFrame({'auc': dummy_auc})
    upset_data = from_memberships(memberships, data=upset_df)
    
    # Adjust intersection_plot_elements to maintain a consistent ratio
    intersection_plot_elements = 5 * n_tasks
    upset = UpSet(upset_data, sum_over='auc', sort_by='degree', show_counts=False, intersection_plot_elements=intersection_plot_elements)
    axes = upset.plot(fig=fig)
    
    # Replace standard 'intersections' axes with our stacked subplots
    intersections_ax = axes['intersections']
    ss = intersections_ax.get_subplotspec()
    fig.delaxes(intersections_ax)
    
    gs = gridspec.GridSpecFromSubplotSpec(len(TASKS), 1, subplot_spec=ss, hspace=0.3)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(data_dict)))
    
    # Calculate positions for vertical lines based on changes in degree (number of tests)
    degrees = [sum(row) for row in upset.intersections.index]
    vlines = []
    for i in range(1, len(degrees)):
        if degrees[i] != degrees[i-1]:
            vlines.append(i - 0.5)
            
    for i, task in enumerate(TASKS):
        ax = fig.add_subplot(gs[i, 0], sharex=axes['matrix'])
        
        # Hide X axis tick labels (the matrix provides context below)
        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        
        for c_idx, (model_name, model_tasks_dict) in enumerate(data_dict.items()):
            y_raw = model_tasks_dict[task]
            
            # Use the dummy upset_data index to create a series for y_raw
            y_series = pd.Series(y_raw, index=upset_data.index)
            
            # Reorder y_series to exactly match the intersections plotted on the x-axis
            y_ordered = y_series.loc[upset.intersections.index].values
            x = np.arange(len(y_ordered))
            
            # Use dashed line for ECG_LORA to indicate it is baseline
            linestyle = '--' if model_name.lower() == "Lora (No lab tests)".lower() else '-'
            ax.plot(x, y_ordered, marker='o', linestyle=linestyle, label=model_name, color=colors[c_idx], linewidth=2, markersize=6)
            
        ax.set_ylabel('AUC', fontsize=12)
        ax.set_title(task, fontsize=14, pad=10, fontweight='bold')
        ax.yaxis.set_major_locator(ticker.MaxNLocator(10)) # Target ~10 ticks per plot
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add vertical lines
        for vl in vlines:
            ax.axvline(x=vl, color='black', linestyle=':', alpha=0.5, linewidth=1.5)
        
    # Add vertical lines to the upset matrix
    for vl in vlines:
        axes['matrix'].axvline(x=vl, color='black', linestyle=':', alpha=0.5, linewidth=1.5)

    # Legend next to the upset matrix
    handles, labels = ax.get_legend_handles_labels()
    axes['matrix'].legend(handles, labels, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0., title="Models")

    # Remove the numbers on the left from the tests (totals axis)
    axes['totals'].set_xticks([])
    axes['totals'].set_xticklabels([])

    fig.suptitle(f"{split_name.capitalize()} AUC", fontsize=20, y=1.05, x=0.6, ha='center', fontweight='bold')

    
    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved stacked {split_name} plot to {output_path}")

def main():
    os.makedirs('reports', exist_ok=True)

    RUNS = {}
    for name, link in RUN_LINKS.items():
        if link:
            RUNS[name] = link.split("/runs/")[-1].split("?")[0]
        else:
            RUNS[name] = None

    api = wandb.Api()

    # Extract data for all models
    all_combinations = []
    memberships = []

    # plot_data[split][model][task] -> list of AUC values
    plot_data = {
        'validate': {model: {task: [] for task in TASKS} for model in RUNS.keys()},
        'test': {model: {task: [] for task in TASKS} for model in RUNS.keys()}
    }

    for model_name, run_id in RUNS.items():
        if not run_id: continue
        
        try:
            run = api.run(f"{ENTITY}/{PROJECT}/{run_id}")
        except Exception as e:
            print(f"Could not fetch run {run_id}: {e}")
            continue
        
        local_dir = os.path.join("non-invasive-training", run.name)
        
        for split in ['validate', 'test']:
            csv_path = os.path.join(local_dir, f"{split}_eval_results.csv")
            
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                
                if not memberships:
                    all_combinations = df['combination'].tolist()
                    memberships = [c.split(", ") for c in all_combinations]
                
                for task in TASKS:
                    plot_data[split][model_name][task] = df[task].tolist()
            else:
                # For models like ECG_LORA that don't vary by lab tests
                for task in TASKS:
                    summary_prefix = 'Valid' if split == 'validate' else 'Test'
                    val = run.summary.get(f"{summary_prefix}/{task} AUC", np.nan)
                    plot_data[split][model_name][task] = val

    # Post-process models with scalar values to match the combination length
    n_combos = len(memberships) if memberships else 1
    for split in ['validate', 'test']:
        for model_name in RUNS.keys():
            for task in TASKS:
                val = plot_data[split][model_name][task]
                if not isinstance(val, list):
                    plot_data[split][model_name][task] = [val] * n_combos

    # Export underlying plot data as CSV in reports directory
    for split in ['validate', 'test']:
        for task in TASKS:
            task_data = {}
            if memberships:
                task_data['combination'] = all_combinations
            for model_name in RUNS.keys():
                task_data[model_name] = plot_data[split][model_name][task]
            df_task = pd.DataFrame(task_data)
            safe_task_name = task.replace(' ', '_').replace('/', '_')
            df_task.to_csv(f"reports/{split}_{safe_task_name}_results.csv", index=False)

    plot_stacked_upset('validate', plot_data['validate'], "reports/valid_stacked_upset.png", memberships, n_combos)
    plot_stacked_upset('test', plot_data['test'], "reports/test_stacked_upset.png", memberships, n_combos)

if __name__ == "__main__":
    main()
