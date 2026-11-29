"""Count near-duplicate clusters that cross the publishers' own train/test splits.

Reads all_images.csv and, per dataset, counts the clusters with images from more
than one publisher split and the clusters with both a training and a test split.

Usage:
    python 04_experiments/src/count_cross_split_clusters.py
"""

import collections
import csv
from pathlib import Path

IMAGE_TABLE = Path(__file__).resolve().parents[2] / "03_datasets" / "processed" / "splits" / "all_images.csv"


def main():
    with open(IMAGE_TABLE, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["usable"] in ("1", "True", "true", "yes")]

    splits = collections.defaultdict(set)
    for r in rows:
        split = r["orig_split"].strip().lower()
        if split:
            splits[(r["dataset"], r["cluster_id"])].add(split)

    more_than_one = collections.Counter()
    train_and_test = collections.Counter()
    for (dataset, _), seen in splits.items():
        if len(seen) > 1:
            more_than_one[dataset] += 1
        if any("train" in s for s in seen) and any("test" in s for s in seen):
            train_and_test[dataset] += 1

    print("Clusters with images from more than one publisher split:")
    print("  ", dict(sorted(more_than_one.items())), "total", sum(more_than_one.values()))
    print("Clusters with images in both a training and a test split:")
    print("  ", dict(sorted(train_and_test.items())), "total", sum(train_and_test.values()))


if __name__ == "__main__":
    main()
