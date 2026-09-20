"""
Convert a raw image dataset into M-Transform .npy representations.

Expected input structure:
    source_dir/
    ├── train/
    │   ├── class_1/
    │   └── class_2/
    └── val/ (or test/)
        └── ...

Output structure (identical layout):
    output_dir/
    ├── train/
    │   ├── class_1/
    │   │   ├── img001.npy
    │   │   └── ...
"""

import os
import argparse
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path

# Allow running from project root
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from m_transform import m_transform


def process_split(src_root: str, dst_root: str, split: str):
    src_split = os.path.join(src_root, split)
    if not os.path.isdir(src_split):
        print(f"Skipping missing split: {split}")
        return

    classes = [d for d in os.listdir(src_split) if os.path.isdir(os.path.join(src_split, d))]
    for cls in classes:
        src_cls = os.path.join(src_split, cls)
        dst_cls = os.path.join(dst_root, split, cls)
        os.makedirs(dst_cls, exist_ok=True)

        images = [f for f in os.listdir(src_cls) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        for fname in tqdm(images, desc=f"{split}/{cls}", leave=False):
            path = os.path.join(src_cls, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            m_map = m_transform(img)
            out_name = os.path.splitext(fname)[0] + ".npy"
            np.save(os.path.join(dst_cls, out_name), m_map)


def main():
    parser = argparse.ArgumentParser(description="Generate M-Transform .npy dataset")
    parser.add_argument("--source_dir", required=True, help="Raw image dataset root")
    parser.add_argument("--output_dir", required=True, help="Where to save .npy files")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    for split in args.splits:
        process_split(args.source_dir, args.output_dir, split)

    print(f"\nDone. M-Transform dataset saved to: {args.output_dir}")


if __name__ == "__main__":
    main()