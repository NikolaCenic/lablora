import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.figure
import matplotlib.gridspec as gridspec
import matplotlib.collections
import matplotlib.ticker
from upsetplot import from_memberships, UpSet

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.figure
import matplotlib.gridspec as gridspec
import matplotlib.collections
import matplotlib.ticker
from upsetplot import from_memberships, UpSet

def plot_merged_upset_plots(thresholds, task='Stenosis', output_filename="merged_upset_plots.png", ncols=1):
    plt.rcParams.update({'font.size': 18})

    # Font / marker sizes (tweak here)
    YLABEL_FONTSIZE = 38      # "AUC ROC"
    TICK_FONTSIZE = 35        # y-axis (and x-axis) tick numbers
    TITLE_FONTSIZE = 40       # "Threshold: ..."
    SET_NAME_FONTSIZE = 40    # Lab / Echo / ECG
    LEGEND_FONTSIZE = 40
    MATRIX_DOT_SIZE = 500     # matrix dots (upsetplot default here is 200)
    MATRIX_LINE_WIDTH = 4   # vertical connectors in the matrix

    # Layout (tweak here)
    FIG_HEIGHT_PER_ROW = 9.5  # inches of figure height per row of line plots (was 7)
    ROW_HSPACE = 0.25         # vertical gap between the line plots (was 0.15)
    N_YTICKS = 7              # approximate number of y ticks
    if not hasattr(matplotlib.figure.SubFigure, 'get_figwidth'):
        matplotlib.figure.SubFigure.get_figwidth = lambda self: self.bbox.width / self.figure.dpi
    if not hasattr(matplotlib.figure.SubFigure, 'get_figheight'):
        matplotlib.figure.SubFigure.get_figheight = lambda self: self.bbox.height / self.figure.dpi
    if not hasattr(matplotlib.figure.SubFigure, 'set_figwidth'):
        matplotlib.figure.SubFigure.set_figwidth = lambda self, val: None
    if not hasattr(matplotlib.figure.SubFigure, 'set_figheight'):
        matplotlib.figure.SubFigure.set_figheight = lambda self, val: None

    handles_labels = {}

    # Preload all data
    all_data = {}
    for threshold in thresholds:
        threshold_str = f"{threshold[0]}_{threshold[1]}"
        json_filename = os.path.join(os.path.dirname(__file__), f"combinations_results_task_{task}_threshold_{threshold_str}.json")
        if not os.path.exists(json_filename):
            print(f"File {json_filename} not found, skipping for merged plot.")
            continue
        with open(json_filename, "r") as f:
            results = json.load(f)
        task_data = {}
        name_map = {
            'ECG Lora': 'ECG LoRA',
            'Concat Fuser Ensemble': 'Fusion Transformer - Individual',
            'Lablora Continual (Rank Stack)': 'LabLoRA - Individual',
            'Concat Fuser (Trained on 3 tests)': 'Fusion Transformer - Joint',
            'Lablora (Trained on 3 tests)': 'LabLoRA - Joint',
        }
        for row in results:
            display_name = row.get('Display Name')
            if not display_name: continue
            display_name = name_map.get(display_name, display_name)
            if display_name not in task_data:
                task_data[display_name] = {'auc_mean': [], 'auc_std': [], 'memberships': []}
            auc_mean = row.get(f'{task} AUC_mean', 0)
            auc_std = row.get(f'{task} AUC_std', 0)
            eval_on = row.get('Evaluated On', '')
            comb_list = [] if (eval_on == "None" or not eval_on) else eval_on.split(" + ")
            task_data[display_name]['auc_mean'].append(auc_mean)
            task_data[display_name]['auc_std'].append(auc_std)
            task_data[display_name]['memberships'].append(comb_list)
        all_data[threshold] = task_data

    # Lay out only thresholds that actually have data, each once, so there are no empty slots
    thresholds = [t for t in dict.fromkeys(thresholds) if t in all_data]
    n_thresholds = len(thresholds)
    if n_thresholds == 0:
        print("No data found for any threshold, nothing to plot.")
        return

    # Default: one column, one row per threshold. Each row keeps the same height as before,
    # and with one column every plot gets the full figure width (twice as wide as with two).
    ncols = max(1, min(ncols, n_thresholds))
    nrows_per_col = (n_thresholds + ncols - 1) // ncols

    fig = plt.figure(figsize=(28, FIG_HEIGHT_PER_ROW * nrows_per_col))

    if ncols > 1:
        subfigs = fig.subfigures(1, ncols, wspace=0.00).flatten()
    else:
        subfigs = [fig]

    # Map thresholds to grid
    for col in range(ncols):
        col_thresholds = []
        for row in range(nrows_per_col):
            idx = col + row * ncols
            if idx < n_thresholds:
                col_thresholds.append(thresholds[idx])

        if not col_thresholds:
            continue
            
        subfig = subfigs[col]
        
        # Determine shared upset matrix from the first available threshold in this column
        best_memberships = None
        for thresh in col_thresholds:
            if thresh in all_data:
                t_data = all_data[thresh]
                max_c = 0
                b_dn = None
                for dn, data in t_data.items():
                    if len(data['memberships']) > max_c:
                        max_c = len(data['memberships'])
                        b_dn = dn
                if b_dn:
                    best_memberships = t_data[b_dn]['memberships']
                    break
        
        if not best_memberships:
            continue
            
        dummy_auc = [1] * len(best_memberships)
        upset_df = pd.DataFrame({'auc': dummy_auc})
        upset_data = from_memberships(best_memberships, data=upset_df)
        
        # Height of the line-plot area in grid units. Scaling it with the number of rows keeps the
        # dot matrix at the same absolute height (2 rows -> 6, the upsetplot default; 3 rows -> 10)
        intersection_elements = int(round(4.5 * nrows_per_col - 3))
        upset = UpSet(upset_data, sum_over='auc', sort_by='degree', show_counts=False, totals_plot_elements=0,
                      intersection_plot_elements=intersection_elements,
                      element_size=None)  # fill the subfigure width instead of a fixed cell size
        
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            axes = upset.plot(fig=subfig)
            
        # Tighten the horizontal margins of this column's grid so the two columns sit closer
        # (defaults are left=0.125, right=0.9 of each half). Inner edges get almost no margin.
        upset_gs = axes['matrix'].get_subplotspec().get_gridspec()
        if ncols == 1:
            upset_gs.update(left=0.04, right=0.98)
        elif col == 0:
            upset_gs.update(left=0.06, right=0.99)
        elif ncols > 1:
            upset_gs.update(left=0.1, right=0.94)

        intersections_ax = axes['intersections']
        ss = intersections_ax.get_subplotspec()
        subfig.delaxes(intersections_ax)
        
        gs = gridspec.GridSpecFromSubplotSpec(nrows_per_col, 1, subplot_spec=ss, hspace=ROW_HSPACE)
        
        if 'matrix' in axes:
            # Larger set names (Lab / Echo / ECG) and larger dots/connectors in the matrix
            axes['matrix'].tick_params(axis='y', labelsize=SET_NAME_FONTSIZE)
            for coll in axes['matrix'].collections:
                if isinstance(coll, matplotlib.collections.PathCollection):
                    coll.set_sizes([MATRIX_DOT_SIZE])
                elif isinstance(coll, matplotlib.collections.LineCollection):
                    coll.set_linewidth(MATRIX_LINE_WIDTH)
            for line in axes['matrix'].lines:
                line.set_linewidth(MATRIX_LINE_WIDTH)
            axes['matrix'].spines['left'].set_visible(False)
            axes['matrix'].spines['right'].set_visible(False)
            axes['matrix'].spines['top'].set_visible(False)
            axes['matrix'].spines['bottom'].set_visible(False)
        if 'shading' in axes:
            axes['shading'].spines['left'].set_visible(False)
            axes['shading'].spines['right'].set_visible(False)
            axes['shading'].spines['top'].set_visible(False)
            axes['shading'].spines['bottom'].set_visible(False)
            # Start the row shading just left of the dot matrix (computed, not hard-coded,
            # so it stays aligned when the margins change)
            m_pos = axes['matrix'].get_position()
            s_pos = axes['shading'].get_position()
            shade_x0 = (m_pos.x0 - s_pos.x0) / s_pos.width - 0.12
            shade_x1 = (m_pos.x1 - s_pos.x0) / s_pos.width + 0.02
            for patch in axes['shading'].patches:
                patch.set_clip_on(False)
                patch.set_x(shade_x0)
                patch.set_width(shade_x1 - shade_x0)

                
        # Draw vertical lines for degree increases
        degrees = upset.intersections.index.to_frame().sum(axis=1).values
        change_indices = np.where(np.diff(degrees) > 0)[0]
        for c_idx in change_indices:
            x_pos = c_idx + 0.5
            if 'matrix' in axes:
                axes['matrix'].axvline(x=x_pos, color='gray', linestyle=':', alpha=0.6, zorder=0)

        for row in range(nrows_per_col):
            idx = col + row * ncols
            if idx >= n_thresholds:
                continue
            threshold = thresholds[idx]
            if threshold not in all_data:
                continue
                
            task_data = all_data[threshold]
            
            ax = subfig.add_subplot(gs[row, 0], sharex=axes['matrix'])
            if row < len(col_thresholds) - 1:
                ax.tick_params(labelbottom=False)
            
            unique_display_names = sorted(task_data.keys())
            
        
            color_dict = {
                'ECG LoRA': "#7A7A7A", 
                'Fusion Transformer - Individual': "#F4A261", 
                'Fusion Transformer - Joint': "#C4520F", 
                'LabLoRA - Individual': '#7FB2E5', 
                'LabLoRA - Joint': '#1F5FA8' 
            }
            # Fallback for any unknown names
            for idx, dn in enumerate(unique_display_names):
                if dn not in color_dict:
                    color_dict[dn] = plt.cm.tab10(idx / 10.0)
            
            min_y, max_y = float('inf'), float('-inf')
            
            for display_name in unique_display_names:
                data = task_data[display_name]
                y_mean_raw = data['auc_mean']
                y_std_raw = data['auc_std']
                
                y_mean_series = pd.Series(y_mean_raw, index=upset_data.index)
                y_std_series = pd.Series(y_std_raw, index=upset_data.index)
                
                y_mean_ordered = y_mean_series.loc[upset.intersections.index].values
                y_std_ordered = y_std_series.loc[upset.intersections.index].values
                
                x = np.arange(len(y_mean_ordered))
                linestyle = '--' if display_name == 'ECG LoRA' else '-'
                
                line, = ax.plot(x, y_mean_ordered, marker='o', linestyle=linestyle, label=display_name, color=color_dict[display_name], linewidth=3, markersize=14)
                ax.fill_between(x, y_mean_ordered - y_std_ordered, y_mean_ordered + y_std_ordered, color=color_dict[display_name], alpha=0.05)
                
                if len(y_mean_ordered) > 0:
                    min_y = min(min_y, np.min(y_mean_ordered - y_std_ordered))
                    max_y = max(max_y, np.max(y_mean_ordered + y_std_ordered))
                
                if display_name not in handles_labels:
                    handles_labels[display_name] = line

            for c_idx in change_indices:
                x_pos = c_idx + 0.5
                ax.axvline(x=x_pos, color='gray', linestyle=':', alpha=0.6, zorder=0)
                    
            ax.set_ylabel('AUC ROC', fontsize=YLABEL_FONTSIZE)
            ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=N_YTICKS, steps=[1, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
            ax.set_xticks(np.arange(len(y_mean_ordered)))
            
            if min_y != float('inf') and max_y != float('-inf'):
                margin = (max_y - min_y) * 0.1
                ax.set_ylim(min_y - margin, max_y + margin)

            if threshold[0] == 70 and threshold[1] == 70:
                thresh_str = "≤50, ≥75"
            else:
                thresh_str = f"≤{threshold[0]}, ≥{threshold[1]}"
            thresh_str = thresh_str.replace('70','75')
            ax.set_title(f"Threshold: {thresh_str}", fontsize=TITLE_FONTSIZE, fontweight='bold')
            ax.grid(axis='y', linestyle='--', alpha=0.7)

    if handles_labels:
        desired_order = [
            'ECG LoRA',
            'Fusion Transformer - Individual',
            'Fusion Transformer - Joint',
            'LabLoRA - Individual',
            'LabLoRA - Joint'
            
            
        ]
        sorted_labels = []
        sorted_handles = []
        for d_label in desired_order:
            if d_label in handles_labels:
                sorted_labels.append(d_label)
                sorted_handles.append(handles_labels[d_label])
                
        for label, handle in handles_labels.items():
            if label not in sorted_labels:
                sorted_labels.append(label)
                sorted_handles.append(handle)
                
        legend_labels = {
            'Concat + ECG LoRA (CLS token ensemble)': 'Concat + ECG LoRA\n(CLS token ensemble)',
            'LabLoRA (LoRA rank stacking)': 'LabLoRA\n(LoRA rank stacking)',
        }
        sorted_labels = [legend_labels.get(l, l) for l in sorted_labels]
        fig.legend(sorted_handles, sorted_labels, loc='upper left', bbox_to_anchor=(1.01, 0.88), ncol=1,
                   fontsize=LEGEND_FONTSIZE, labelspacing=0.9)
        
    output_path = os.path.join(os.path.dirname(__file__), output_filename)
    plt.savefig(output_path, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved merged plot to {output_path} and its PDF version")
if __name__ == '__main__':
    THRESHOLDS = [ (0,90), (50, 90),  (70,70)] 
    
    plot_merged_upset_plots(THRESHOLDS, output_filename="merged_upset_plots_all.png")