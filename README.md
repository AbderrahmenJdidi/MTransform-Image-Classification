# Invariant Image Classification using M-Transform and Deep Learning

**Academic Project** — September 2024 – January 2025  
**Author**: Abderrahmen Jedidi  
**Collaborators**: Belhiba Mohamed Mehdi, Hamed Yahya

## Overview

This project investigates scale and rotation invariant image classification by combining the M-Transform with a custom deep neural network.

The M-Transform converts an image into a spectral representation that is theoretically invariant to rotation and scale. A dedicated CNN (MCNNv3) is then trained directly on these representations.

## Key Contributions

- Clean implementation of the M-Transform
- Custom CNN architecture (MCNNv3) adapted to single-channel invariant maps
- Full experimental pipeline (preprocessing → training → evaluation)
- Evaluation on Caltech-101, COIL-100 and AFHQ

## Installation

git clone https://github.com/AbderrahmenJdidi/MTransform-Image-Classification
cd m-transform-invariant-classification
pip install -r requirements.txt

## Quick Start

### 1. Generate M-Transform representations

python scripts/preprocess_m_transform.py \
  --source_dir /path/to/raw/dataset \
  --output_dir /path/to/mtransform_dataset \
  --splits train val

### 2. Train the model

python src/train.py \
  --train_dir /path/to/mtransform_dataset/train \
  --val_dir /path/to/mtransform_dataset/val \
  --batch_size 32 \
  --epochs 60 \
  --lr 1e-3 \
  --save_path mcnnv3_best.pth

## How the .npy files are obtained

Raw RGB images are processed by the M-Transform:

1. Convert to grayscale + center crop + resize to 256×256
2. Apply log-polar transform
3. Compute 2D FFT (angular + radial axes)
4. Take magnitude spectrum, log-scale and normalize
5. Save as single-channel .npy file

This step is fully reproducible with scripts/preprocess_m_transform.py.

## Datasets

- Caltech-101 : https://data.caltech.edu/records/mzrjq-6wc02
- COIL-100 : https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php
- AFHQ : https://github.com/clovaai/stargan-v2

## Citation

If you use this work, please credit the authors of the project.