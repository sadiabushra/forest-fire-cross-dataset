"""Near-duplicate audit of the sealed Boreal Forest Fire set (Subset A); no model is used.

Fingerprints every image straight from the zip, compares it with all images of
the eight datasets (exact SHA-256 and pHash/dHash near-copies, same limits and
dark-image test as find_near_duplicates.py), and groups Boreal's own
near-identical frames. Writes boreal_images.csv, matches_with_datasets.csv and
summary.md to 03_datasets/processed/sealed_boreal/.

Usage:
    python 04_experiments/src/audit_sealed_boreal.py
"""

import csv
import hashlib
import io
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from inventory import phash, dhash
from find_near_duplicates import (MAX_PHASH_DISTANCE, MAX_DHASH_DISTANCE, DARK_BRIGHTNESS,
                                  DARK_MIN_CORRELATION, DARK_MIN_CORRELATION_IF_SAME_PIXELS,
                                  DARK_MAX_PIXEL_DIFFERENCE, DARK_MAX_COLOUR_BALANCE_DIFFERENCE,
                                  correlation, colour_balance_difference, small_colour_picture,
                                  make_clusters)

PROJECT = Path(__file__).resolve().parents[2]
ZIP_FILE = PROJECT / "03_datasets" / "raw" / "SEALED_Boreal_Forest_Fire" / "Boreal-Forest-Fire-Subset-A.zip"
MANIFEST_FOLDER = PROJECT / "03_datasets" / "processed" / "manifest"
OUTPUT_FOLDER = PROJECT / "03_datasets" / "processed" / "sealed_boreal"

MANIFESTS = {"R1": "R1", "R2": "R2", "R3": "R3", "R4": "R4", "S1": "S1", "S2": "S2", "S3": "S3",
             "S4": "ALT_WILDFIRE", "DeepFire": "ALT_DEEPFIRE"}

SITES = ["Evo", "Heinola", "Karkkila", "Ruokolahti"]


def list_boreal_images():
    """Return one dict per image with its site, folder and label file."""
    with zipfile.ZipFile(ZIP_FILE) as z:
        names = set(z.namelist())
        label_text = {}
        rows = []
        for name in sorted(names):
            parts = name.split("/")
            if len(parts) < 2 or not parts[-2].endswith("-Images") or not name.lower().endswith(".jpg"):
                continue
            folder = parts[-2][:-len("-Images")]
            file = parts[-1]
            site = folder if folder != "Empty" else next(s for s in SITES if file.lower().startswith(s.lower()))
            label_name = name.replace("-Images/", "-Labels/")[:-4] + ".txt"
            boxes = 0
            if label_name in names:
                boxes = len([line for line in z.read(label_name).decode("utf-8").splitlines() if line.strip()])
            rows.append({"zip_path": name, "file": file, "site": site, "empty": int(folder == "Empty"),
                         "has_label_file": int(label_name in names), "smoke_boxes": boxes})
    return rows


def fingerprint(zip_path):
    """Same steps as inventory.py: full decode, grey, pHash and dHash; plus a 32x32 colour picture."""
    with zipfile.ZipFile(ZIP_FILE) as z:
        data = z.read(zip_path)
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        width, height = im.size
        gray = im.convert("L")
        small = im.convert("RGB").resize((32, 32), Image.Resampling.BOX)
    result = {"sha256": hashlib.sha256(data).hexdigest(), "width": width, "height": height,
              "phash": phash(gray), "dhash": dhash(gray)}
    gray.thumbnail((512, 512), Image.Resampling.LANCZOS, reducing_gap=3.0)
    result["mean_lum"] = round(float(np.asarray(gray, dtype=np.float32).mean()), 2)
    return result, np.asarray(small, dtype=np.float32)


def load_other_images():
    """Same images as the main audit: readable, no BoWFire 50x50 patches, no almost-blank images."""
    others = []
    for dataset, manifest in MANIFESTS.items():
        with open(MANIFEST_FOLDER / f"{manifest}.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["readable"] != "1" or row["subset"] == "patch_50px" or "near_constant" in row["flags"]:
                    continue
                others.append({"dataset": dataset, "rel_path": row["rel_path"], "sha256": row["sha256"],
                               "phash": row["phash"], "dhash": row["dhash"], "mean_lum": float(row["mean_lum"])})
    return others


def as_numbers(rows):
    return (np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64),
            np.array([int(r["dhash"], 16) for r in rows], dtype=np.uint64))


def close_pairs(p_a, d_a, p_b, d_b, same_set):
    """All (i, j, pHash distance, dHash distance) with image i of set A close to image j of set B."""
    pairs = []
    for start in range(0, len(p_a), 64):
        p = np.bitwise_count(p_a[start:start + 64, None] ^ p_b[None, :])
        d = np.bitwise_count(d_a[start:start + 64, None] ^ d_b[None, :])
        for r, c in zip(*np.nonzero((p <= MAX_PHASH_DISTANCE) & (d <= MAX_DHASH_DISTANCE))):
            i = start + r
            if same_set and c <= i:
                continue
            pairs.append((int(i), int(c), int(p[r, c]), int(d[r, c])))
    return pairs


def passes_dark_test(a, b):
    """The second test of the main audit, used when one of the two images is dark."""
    corr = correlation(a, b)
    same_pixels = corr >= DARK_MIN_CORRELATION_IF_SAME_PIXELS and float(np.abs(a - b).mean()) <= DARK_MAX_PIXEL_DIFFERENCE
    return (corr >= DARK_MIN_CORRELATION or same_pixels) and \
        colour_balance_difference(a, b) <= DARK_MAX_COLOUR_BALANCE_DIFFERENCE


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    boreal = list_boreal_images()
    print(f"Boreal: {len(boreal)} images in the zip. Making fingerprints...")
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(fingerprint, [r["zip_path"] for r in boreal], chunksize=16))
    pictures = []
    for row, (info, small) in zip(boreal, results):
        row.update(info)
        pictures.append(small)

    others = load_other_images()
    print(f"Other datasets: {len(others)} images")

    boreal_sha = Counter(r["sha256"] for r in boreal)
    exact_inside = sum(n - 1 for n in boreal_sha.values() if n > 1)
    other_sha = defaultdict(list)
    for j, r in enumerate(others):
        other_sha[r["sha256"]].append(j)

    p_b, d_b = as_numbers(boreal)
    p_o, d_o = as_numbers(others)
    cross = close_pairs(p_b, d_b, p_o, d_o, same_set=False)
    kept_cross, rejected_cross = [], 0
    for i, j, p, d in cross:
        if min(boreal[i]["mean_lum"], others[j]["mean_lum"]) < DARK_BRIGHTNESS:
            if not passes_dark_test(pictures[i], small_colour_picture(others[j]["rel_path"])):
                rejected_cross += 1
                continue
        kept_cross.append((i, j, p, d, "near"))
    for i, r in enumerate(boreal):
        for j in other_sha.get(r["sha256"], []):
            kept_cross.append((i, j, 0, 0, "exact"))

    inside = close_pairs(p_b, d_b, p_b, d_b, same_set=True)
    kept_inside = []
    rejected_inside = 0
    for i, j, p, d in inside:
        if min(boreal[i]["mean_lum"], boreal[j]["mean_lum"]) < DARK_BRIGHTNESS and \
                not passes_dark_test(pictures[i], pictures[j]):
            rejected_inside += 1
            continue
        kept_inside.append((i, j, p, d))
    groups = make_clusters(len(boreal), kept_inside)
    for row, group in zip(boreal, groups):
        row["group"] = group

    columns = ["file", "site", "empty", "has_label_file", "smoke_boxes", "width", "height", "mean_lum",
               "sha256", "phash", "dhash", "group", "zip_path"]
    with open(OUTPUT_FOLDER / "boreal_images.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(boreal)
    with open(OUTPUT_FOLDER / "matches_with_datasets.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["boreal_file", "site", "kind", "phash_distance", "dhash_distance", "dataset", "other_image"])
        for i, j, p, d, kind in kept_cross:
            writer.writerow([boreal[i]["file"], boreal[i]["site"], kind, p, d, others[j]["dataset"], others[j]["rel_path"]])

    lines = ["# Sealed set check: Boreal Forest Fire, Subset A", "",
             "No model was used. Only image fingerprints were compared (same limits as find_near_duplicates.py:",
             f"pHash <= {MAX_PHASH_DISTANCE} and dHash <= {MAX_DHASH_DISTANCE}, second test for dark images).", "",
             "## Images per site", "",
             "| Site | With smoke | Without smoke | Total | Smoke boxes | Groups of near-identical frames |",
             "|---|---|---|---|---|---|"]
    for site in SITES:
        rows = [r for r in boreal if r["site"] == site]
        smoke = sum(1 for r in rows if not r["empty"])
        lines.append(f"| {site} | {smoke} | {len(rows) - smoke} | {len(rows)} | "
                     f"{sum(r['smoke_boxes'] for r in rows)} | {len({r['group'] for r in rows})} |")
    smoke = sum(1 for r in boreal if not r["empty"])
    lines.append(f"| **All** | {smoke} | {len(boreal) - smoke} | {len(boreal)} | "
                 f"{sum(r['smoke_boxes'] for r in boreal)} | {len(set(groups))} |")
    no_box = sum(1 for r in boreal if not r["empty"] and r["smoke_boxes"] == 0)
    boxed_empty = sum(1 for r in boreal if r["empty"] and r["smoke_boxes"] > 0)
    lines += ["", f"Images in a smoke folder without any box: {no_box}. Images in the empty folder with a box: {boxed_empty}.",
              f"Exact copies inside Boreal (same SHA-256): {exact_inside}.", "",
              "## Overlap with the other datasets", "",
              f"Pairs whose fingerprints matched: {len(cross)}; rejected by the dark-image test: {rejected_cross}.", "",
              "| Dataset | Exact copies | Near-copies | Boreal images involved |", "|---|---|---|---|"]
    for dataset in MANIFESTS:
        found = [m for m in kept_cross if others[m[1]]["dataset"] == dataset]
        lines.append(f"| {dataset} | {sum(1 for m in found if m[4] == 'exact')} | "
                     f"{sum(1 for m in found if m[4] == 'near')} | {len({m[0] for m in found})} |")
    lines.append(f"| **Any** | | | {len({m[0] for m in kept_cross})} |")
    sizes = Counter(Counter(groups).values())
    lines += ["", "## Near-identical frames inside Boreal", "",
              f"Matching pairs kept: {len(kept_inside)} (rejected by the dark-image test: {rejected_inside}).",
              f"Groups: {len(set(groups))} for {len(boreal)} images; largest group: {max(Counter(groups).values())} images; "
              f"images alone in their group: {sizes.get(1, 0)}.", ""]
    (OUTPUT_FOLDER / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
