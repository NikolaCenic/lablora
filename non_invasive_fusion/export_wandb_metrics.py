"""
Export classification metrics (F1, precision, recall, specificity, sensitivity, AUC)
from the W&B runs behind the stenosis results table into one CSV.

Usage (on a machine where you are logged in to W&B, `wandb login --host <host>`):
    pip install wandb pandas
    python export_wandb_metrics.py --base-url https://forge.coreweave.com/wandb

Output: stenosis_metrics.csv with one row per (method, threshold) and one column per
metric found in the run summary. Metric keys are matched by name (case-insensitive),
so all summary keys containing f1/precision/recall/specificity/sensitivity/auc are kept.
"""

import argparse
import re

import pandas as pd
import wandb

THRESHOLDS = ["25|90", "25|70", "50|90", "70|70"]

# (train lab tests, inference lab tests, method, [run URL per threshold])
RUNS = [
    ("All", "3", "XGBoost Labs", [
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/6rix89a2",
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/0f2jt06q",
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/idxg3he3",
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/tnrox1fu"]),
    ("None", "-", "XGBoost ECG", [
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/2d941y69",
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/1kvat4uk",
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/zpe723tl",
        "nikolacenic/non-invasive-stenosis-cls-non_invasive_fusion/runs/uzrw30jd"]),
    ("None", "-", "ECG LoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/j76w4inb",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/ysqzhonf",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/q9p7kaqj",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/yq1ek5fg"]),
    ("Troponin", "1", "LabLoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/ue3tb7bu",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/6jswmi9y",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/r6m8oomd",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/qdisvoqp"]),
    ("Creatinine", "1", "LabLoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/hosjavyn",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/pbgy3kr9",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/01u02m3h",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/w6005wcv"]),
    ("Potassium", "1", "LabLoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/0vkoe6zu",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/0fb6c1re",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/uigf3l2b",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/zvljtc5a"]),
    ("Troponin", "1", "Concat + ECG LoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/hwfyn0xr",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/dph3bes1",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/b0zo5r7d",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/07pbib1n"]),
    ("Creatinine", "1", "Concat + ECG LoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/81bqt4lj",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/lqhbkxpg",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/y7m276ls",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/f3empo7d"]),
    ("Potassium", "1", "Concat + ECG LoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/36yf8cke",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/rtuyg710",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/bgfj8mz3",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/q0p1zm9h"]),
    ("Individual", "3", "LabLoRA (rank stacking)", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/befoo3ad",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/1tz5ot10",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/pgdnej22",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/uopimo35"]),
    ("Individual", "3", "Concat + ECG LoRA (ensemble)", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/vaj4o4fz",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/crs6rnlt",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/d4gig4ty",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/6mwujd1e"]),
    ("All three (joint)", "3", "LabLoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/btaa8ng2",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/4xncb5yj",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/mo63qavl",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/1dadygta"]),
    ("All three (joint)", "3", "Concat + ECG LoRA", [
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/5erw0dlv",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/39t4e9t3",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/jdhu1m55",
        "nikolacenic/non-invasive-stenosis-cls-eval/runs/chv7bkht"]),
]

METRIC_PATTERN = re.compile(r"f1|precision|recall|specificity|sensitivity|auc", re.I)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="https://api.forge.coreweave.com",
                        help="W&B server URL (as used for `wandb login --host`)")
    parser.add_argument("--out", default="stenosis_metrics.csv")
    args = parser.parse_args()

    api = wandb.Api(overrides={"base_url": args.base_url}, timeout=60)
    rows = []
    for train, infer, method, paths in RUNS:
        for threshold, path in zip(THRESHOLDS, paths):
            row = {"train_lab_tests": train, "inference_lab_tests": infer,
                   "method": method, "threshold": threshold, "run": path}
            try:
                summary = api.run(path).summary
                for key, value in summary.items():
                    if METRIC_PATTERN.search(key) and "95ci" in key.lower() and isinstance(value, str):
                        row[key] = value
            except Exception as e:  # keep going if one run fails
                row["error"] = str(e)
            rows.append(row)
            print(f"{method:32s} {threshold}: {len(row) - 5} metrics")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {len(df)} rows to {args.out}")
    print("Metric columns found:", [c for c in df.columns if METRIC_PATTERN.search(c)])


if __name__ == "__main__":
    main()
