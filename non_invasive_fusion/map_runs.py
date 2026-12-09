import os
import re
from datetime import datetime
import json

wandb_dir = "wandb"
training_dir = "non-invasive-training"

wandb_runs = {}
for d in os.listdir(wandb_dir):
    if not d.startswith("run-"):
        continue
    m = re.match(r"run-(\d{8}_\d{6})-(.*)", d)
    if m:
        dt_str, run_id = m.groups()
        dt = datetime.strptime(dt_str, "%Y%m%d_%H%M%S")
        wandb_runs[run_id] = dt

training_runs = {}
for d in os.listdir(training_dir):
    if not os.path.isdir(os.path.join(training_dir, d)):
        continue
    m = re.match(r"(\d{2}_\d{2}_\d{2}:\d{2}:\d{2})-(.*)", d)
    if m:
        dt_str, rest = m.groups()
        # Add year to match with wandb format (assuming 2026 based on previous logs)
        dt = datetime.strptime(f"2026_{dt_str}", "%Y_%m_%d_%H:%M:%S")
        training_runs[d] = dt

matches = {}
for run_id, wandb_dt in wandb_runs.items():
    best_match = None
    best_diff = float("inf")
    for t_dir, t_dt in training_runs.items():
        diff = abs((wandb_dt - t_dt).total_seconds())
        # The timestamps should be very close, usually within a few seconds
        if diff < 15 and diff < best_diff:
            best_diff = diff
            best_match = t_dir
    if best_match:
        matches[run_id] = os.path.join("/home/nikolac/non-invasive-stenosis-cls/non-invasive-training", best_match)

with open("run_matches.json", "w") as f:
    json.dump(matches, f, indent=2)
print("Saved mapping to run_matches.json")