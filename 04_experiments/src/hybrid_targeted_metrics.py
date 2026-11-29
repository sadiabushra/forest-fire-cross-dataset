"""Targeted RQ3 criteria of the hybrid model from the saved predictions (no retraining).

For ViT-B/16 alone and every hybrid step trained on one dataset: smoke-only
recall and recall at 3/5/10% false alarms on the cross-dataset test sets, mean
and standard deviation over seeds. Writes hybrid_targeted_metrics.csv.

Usage:
    python 04_experiments/src/hybrid_targeted_metrics.py --results RESULTS_FOLDER [--train R4]
"""

import argparse
import csv
import glob
import os
import re
import statistics

DEFAULT_SPLIT_FILE = "03_datasets/processed/upload/splits/within_dataset.csv"
FALSE_ALARM_LEVELS = [0.03, 0.05, 0.10]
THRESHOLD = 0.5


def read_options():
    parser = argparse.ArgumentParser(description="Targeted RQ3 criteria from saved predictions.")
    parser.add_argument("--results", default="04_experiments/results_tf")
    parser.add_argument("--splits", default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--train", default="R4", help="training dataset of the runs to compare")
    return parser.parse_args()


def read_sub_labels(path):
    """image path -> fire / smoke / fire_and_smoke (positives only)."""
    sub = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["l2"] != "fire_or_smoke":
                continue
            label = row["l4"]
            if not label and row["dataset"] == "S2":
                label = "smoke"
            if not label and row["dataset"] == "S3":
                label = "fire"
            sub[row["image"]] = label
    return sub


def recall_at_false_alarms(probs, labels, level):
    """Share of fire images caught when only `level` of no-fire images are called fire."""
    negatives = sorted([p for p, y in zip(probs, labels) if y == 0], reverse=True)
    positives = [p for p, y in zip(probs, labels) if y == 1]
    if not negatives or not positives:
        return None
    allowed = int(len(negatives) * level)
    threshold = negatives[allowed] if allowed < len(negatives) else -1.0
    return sum(p > threshold for p in positives) / len(positives)


def variant_of(run, train):
    """Run folder name -> model variant, or None if the run is not part of the comparison."""
    if run.endswith("_QUICK") or not run.startswith(f"within_{train}_"):
        return None
    if f"within_{train}_vit_b16_finetuned_seed" in run:
        return "vit_b16"
    m = re.match(rf"within_{train}_hybrid-(\w+?)-(concat|transformer)_finetuned_seed\d+(.*)$", run)
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}" + m.group(3).replace("_mixstyle", "+mixstyle").replace("_syn", "+syn")


def run_metrics(path, train, sub):
    """Mean over the cross-dataset test sets of one run."""
    by_test = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["test_dataset"] == train:
                continue
            by_test.setdefault(row["test_dataset"], []).append(row)

    smoke, at_level = [], {lvl: [] for lvl in FALSE_ALARM_LEVELS}
    for rows in by_test.values():
        probs = [float(r["fire_probability"]) for r in rows]
        labels = [int(r["label"]) for r in rows]
        smoke_probs = [p for p, r in zip(probs, rows) if sub.get(r["image"]) == "smoke"]
        if smoke_probs:
            smoke.append(sum(p >= THRESHOLD for p in smoke_probs) / len(smoke_probs))
        for lvl in FALSE_ALARM_LEVELS:
            value = recall_at_false_alarms(probs, labels, lvl)
            if value is not None:
                at_level[lvl].append(value)
    result = {"smoke_recall": statistics.mean(smoke)}
    for lvl in FALSE_ALARM_LEVELS:
        result[f"recall_at_{int(lvl * 100)}pct_fa"] = statistics.mean(at_level[lvl])
    return result


def main():
    options = read_options()
    sub = read_sub_labels(options.splits)
    per_variant = {}
    for folder in sorted(glob.glob(os.path.join(options.results, "within_*"))):
        variant = variant_of(os.path.basename(folder), options.train)
        path = os.path.join(folder, "predictions.csv")
        if variant and os.path.exists(path):
            per_variant.setdefault(variant, []).append(run_metrics(path, options.train, sub))

    rows = []
    for variant, runs in per_variant.items():
        row = {"variant": variant, "train_dataset": options.train, "seeds": len(runs)}
        for key in runs[0]:
            values = [r[key] for r in runs]
            row[f"{key}_mean"] = round(statistics.mean(values), 4)
            row[f"{key}_std"] = round(statistics.stdev(values), 4) if len(values) > 1 else ""
        rows.append(row)
        print(row)

    out = os.path.join(options.results, "hybrid_targeted_metrics.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", out)


if __name__ == "__main__":
    main()
