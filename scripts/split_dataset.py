"""
Simple utility to create a train/test split from a flat class-folder dataset.
"""

import os
import shutil
import random
import argparse
from tqdm import tqdm


def split_dataset(source_dir: str, output_dir: str, train_ratio: float = 0.8, seed: int = 42):
    random.seed(seed)
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]

    for cls in tqdm(classes, desc="Splitting"):
        src = os.path.join(source_dir, cls)
        images = [f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png", ".npy"))]
        random.shuffle(images)

        n_train = int(len(images) * train_ratio)
        train_imgs = images[:n_train]
        test_imgs = images[n_train:]

        for split_name, img_list in [("train", train_imgs), ("test", test_imgs)]:
            dst = os.path.join(output_dir, split_name, cls)
            os.makedirs(dst, exist_ok=True)
            for fname in img_list:
                shutil.copy(os.path.join(src, fname), os.path.join(dst, fname))

    print(f"Split completed → {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    args = parser.parse_args()
    split_dataset(args.source_dir, args.output_dir, args.train_ratio)