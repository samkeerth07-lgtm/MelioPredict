"""
Prepares a balanced 2-class train/validation/test dataset from ISIC 2019
(e.g., ISIC_2019_Test_Input + ISIC_2019_Test_GroundTruth.csv).

Class mapping:
  - suspicious_lesion : MEL, BCC, SCC, AK (malignant / pre-malignant / suspicious)
  - benign_other      : NV, BKL, DF, VASC (benign / non-suspicious skin lesions)
  (UNK / unknown rows are skipped)

Usage:
  python backend/image_model/prepare_isic_dataset.py ^
    --images_dir "C:/path/to/ISIC_2019_Test_Input" ^
    --csv_path "C:/path/to/ISIC_2019_Test_GroundTruth.csv" ^
    --output_dir "d:/MelioPredict-1/dataset" ^
    --max_per_class 1000
"""

import argparse
import os
import random
import shutil
from typing import List, Tuple
import pandas as pd

SUSPICIOUS_COLS = ["MEL", "BCC", "SCC", "AK"]
BENIGN_COLS = ["NV", "BKL", "DF", "VASC"]


def prepare_isic_splits(
    images_dir: str,
    csv_path: str,
    output_dir: str,
    max_per_class: int = 1000,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Ground truth CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    id_col = "image" if "image" in df.columns else df.columns[0]

    avail_susp = [c for c in SUSPICIOUS_COLS if c in df.columns]
    avail_benign = [c for c in BENIGN_COLS if c in df.columns]
    if not avail_susp or not avail_benign:
        raise ValueError(
            f"Expected ISIC diagnostic columns ({SUSPICIOUS_COLS} / {BENIGN_COLS}) in {csv_path}. "
            f"Found columns: {list(df.columns)}"
        )

    suspicious_files: List[str] = []
    benign_files: List[str] = []
    missing_count = 0

    for _, row in df.iterrows():
        img_id = str(row[id_col]).strip()
        # Support filenames with or without .jpg extension
        candidates = [img_id] if img_id.lower().endswith((".jpg", ".jpeg", ".png")) else [f"{img_id}.jpg", f"{img_id}.jpeg", f"{img_id}.png"]
        img_path = None
        for cand in candidates:
            p = os.path.join(images_dir, cand)
            if os.path.isfile(p):
                img_path = p
                break
        if img_path is None:
            missing_count += 1
            continue

        is_susp = any(float(row[c]) >= 0.5 for c in avail_susp)
        is_benign = any(float(row[c]) >= 0.5 for c in avail_benign)

        if is_susp:
            suspicious_files.append(img_path)
        elif is_benign:
            benign_files.append(img_path)
        # UNK or unlabeled rows are skipped

    rng = random.Random(seed)
    rng.shuffle(suspicious_files)
    rng.shuffle(benign_files)

    if max_per_class > 0:
        suspicious_files = suspicious_files[:max_per_class]
        benign_files = benign_files[:max_per_class]

    print(f"Matched images -> suspicious_lesion: {len(suspicious_files)}, benign_other: {len(benign_files)} (skipped missing: {missing_count})")

    def _split_list(items: List[str]) -> Tuple[List[str], List[str], List[str]]:
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]

    class_splits = {
        "suspicious_lesion": _split_list(suspicious_files),
        "benign_other": _split_list(benign_files),
    }

    split_names = ["train", "validation", "test"]
    for cls_name, splits in class_splits.items():
        for split_name, files in zip(split_names, splits):
            dest_dir = os.path.join(output_dir, split_name, cls_name)
            os.makedirs(dest_dir, exist_ok=True)
            for src in files:
                shutil.copy2(src, os.path.join(dest_dir, os.path.basename(src)))
            print(f"  Copied {len(files):4d} -> {dest_dir}")

    print(f"\n[OK] Dataset ready in: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Prepare balanced 2-class splits from ISIC 2019")
    parser.add_argument("--images_dir", required=True, help="Folder containing ISIC JPEG images")
    parser.add_argument("--csv_path", required=True, help="Path to ISIC GroundTruth CSV")
    parser.add_argument(
        "--output_dir",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "dataset"),
        help="Output dataset root directory (creates train/validation/test)",
    )
    parser.add_argument("--max_per_class", type=int, default=1000, help="Max images per class (0 for all)")
    args = parser.parse_args()

    prepare_isic_splits(
        images_dir=args.images_dir,
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
