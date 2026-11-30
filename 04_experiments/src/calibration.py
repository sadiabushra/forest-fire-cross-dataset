"""Calibration and confidence of every run, from the saved predictions (no retraining).

Per run and test dataset: expected calibration error (15 bins), Brier score,
mean confidence minus accuracy, confidence of the wrong predictions, and
accuracy / macro-F1 on the 80% and 50% most confident predictions. Writes
calibration_runs.csv, calibration_summary.csv and reliability_bins.csv.

Usage:
    python 04_experiments/src/calibration.py --results RESULTS_FOLDER [...] [--out FOLDER]
"""

import argparse
import csv
import re
import statistics
from pathlib import Path

import numpy as np

THRESHOLD = 0.5
BINS = 15
HIGH_CONFIDENCE = 0.9
COVERAGES = [0.8, 0.5]

RUN_NAME = re.compile(r"within_(R\d)_(.+)_(finetuned|frozen)_seed(\d+)(.*)$")


def read_options():
    parser = argparse.ArgumentParser(description="Calibration and confidence of every run.")
    parser.add_argument("--results", nargs="+", default=["04_experiments/results_tf"],
                        help="results folders with the run folders (baselines, hybrid)")
    parser.add_argument("--out", default="", help="where to write the tables (default: the first --results folder)")
    return parser.parse_args()


def macro_f1(labels, predicted):
    """Mean of the F1 of the fire class and the F1 of the non-fire class."""
    values = []
    for c in (0, 1):
        tp = int(((predicted == c) & (labels == c)).sum())
        fp = int(((predicted == c) & (labels != c)).sum())
        fn = int(((predicted != c) & (labels == c)).sum())
        values.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(values) / 2


def bin_table(confidence, correct):
    """Per confidence bin: number of images, sum of confidence, number correct."""
    index = np.minimum((confidence * BINS).astype(int), BINS - 1)
    return [(int((index == b).sum()), float(confidence[index == b].sum()), int(correct[index == b].sum()))
            for b in range(BINS)]


def measures(labels, probs):
    predicted = (probs >= THRESHOLD).astype(int)
    confidence = np.where(predicted == 1, probs, 1 - probs)
    correct = predicted == labels
    bins = bin_table(confidence, correct)
    n = len(labels)
    ece = sum(abs(s / k - c / k) * k / n for k, s, c in bins if k)
    wrong = ~correct
    row = {"images": n, "accuracy": float(correct.mean()), "macro_f1": macro_f1(labels, predicted),
           "mean_confidence": float(confidence.mean()),
           "overconfidence": float(confidence.mean() - correct.mean()),
           "ece": ece, "brier": float(((probs - labels) ** 2).mean()),
           "errors": int(wrong.sum()),
           "mean_confidence_of_errors": float(confidence[wrong].mean()) if wrong.any() else None,
           "share_of_errors_confidence_ge_0.9": float((confidence[wrong] >= HIGH_CONFIDENCE).mean()) if wrong.any() else None}
    order = np.argsort(-confidence, kind="stable")
    for coverage in COVERAGES:
        keep = order[:max(1, int(round(coverage * n)))]
        row[f"accuracy_top{int(coverage * 100)}"] = float(correct[keep].mean())
        row[f"macro_f1_top{int(coverage * 100)}"] = macro_f1(labels[keep], predicted[keep])
    return row, bins


def read_predictions(path):
    by_test = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_test.setdefault(r["test_dataset"], ([], []))
            by_test[r["test_dataset"]][0].append(int(r["label"]))
            by_test[r["test_dataset"]][1].append(float(r["fire_probability"]))
    return {t: (np.array(l), np.array(p)) for t, (l, p) in by_test.items()}


def write_csv(path, rows):
    columns = []
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(column)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    options = read_options()
    out = Path(options.out or options.results[0])

    run_rows = []
    pooled_bins = {}
    for folder in options.results:
        for path in sorted(Path(folder).glob("within_*/predictions.csv")):
            match = RUN_NAME.match(path.parent.name)
            if not match or path.parent.name.endswith("_QUICK"):
                continue
            train, model, mode, seed, suffix = match.groups()
            model += suffix
            for test, (labels, probs) in read_predictions(path).items():
                kind = "within" if test == train else "cross"
                row, bins = measures(labels, probs)
                run_rows.append({"run": path.parent.name, "model": model, "mode": mode, "seed": int(seed),
                                 "train_dataset": train, "test_dataset": test, "kind": kind} |
                                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
                total = pooled_bins.setdefault((model, mode, kind), [[0, 0.0, 0] for _ in range(BINS)])
                for b, (k, s, c) in enumerate(bins):
                    total[b][0] += k
                    total[b][1] += s
                    total[b][2] += c

    groups = {}
    for row in run_rows:
        groups.setdefault((row["model"], row["mode"], row["kind"]), []).append(row)
    numbers = ["accuracy", "macro_f1", "mean_confidence", "overconfidence", "ece", "brier",
               "mean_confidence_of_errors", "share_of_errors_confidence_ge_0.9"] + \
              [f"{m}_top{int(c * 100)}" for c in COVERAGES for m in ("accuracy", "macro_f1")]
    summary = []
    for (model, mode, kind), rows in sorted(groups.items()):
        line = {"model": model, "mode": mode, "kind": kind, "runs": len({r["run"] for r in rows}),
                "test_sets": len(rows)}
        for name in numbers:
            values = [r[name] for r in rows if r[name] is not None]
            line[name] = round(statistics.mean(values), 4) if values else None
        summary.append(line)

    bin_rows = []
    for (model, mode, kind), bins in sorted(pooled_bins.items()):
        for b, (k, s, c) in enumerate(bins):
            bin_rows.append({"model": model, "mode": mode, "kind": kind,
                             "bin": f"{b / BINS:.3f}-{(b + 1) / BINS:.3f}", "images": k,
                             "mean_confidence": round(s / k, 4) if k else None,
                             "accuracy": round(c / k, 4) if k else None})

    write_csv(out / "calibration_runs.csv", run_rows)
    write_csv(out / "calibration_summary.csv", summary)
    write_csv(out / "reliability_bins.csv", bin_rows)
    print(f"{len(run_rows)} run x test set rows; tables written to {out}")
    print(f"{'model':45s} {'mode':9s} {'kind':6s} {'ECE':>6s} {'over':>6s} {'acc':>6s} {'conf.err':>8s} {'err>=.9':>7s} {'F1@50%':>7s}")
    for s in summary:
        print(f"{s['model']:45s} {s['mode']:9s} {s['kind']:6s} {s['ece']:6.3f} {s['overconfidence']:6.3f} "
              f"{s['accuracy']:6.3f} {s['mean_confidence_of_errors']:8.3f} {s['share_of_errors_confidence_ge_0.9']:7.3f} "
              f"{s['macro_f1_top50']:7.3f}")


if __name__ == "__main__":
    main()
