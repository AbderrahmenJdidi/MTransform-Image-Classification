# Experimental Pipeline

This document describes the complete workflow used in the project.

## 1. Datasets
- **Caltech-101**
- **COIL-100**
- **AFHQ** (Animal Faces-HQ)

## 2. Preprocessing steps
1. Optional train/test split (`scripts/split_dataset.py`)
2. Conversion of every image into its **M-Transform** representation  
   → `scripts/preprocess_m_transform.py`  
   → produces single-channel `.npy` files organised in the same folder hierarchy

## 3. Model
A custom CNN (**MCNNv3**) was designed specifically for the single-channel M-Transform maps.  
It uses:
- Depthwise separable convolutions
- Residual blocks
- Squeeze-and-Excitation (SE) modules

## 4. Training
- Mixed-precision training
- AdamW optimiser
- Early stopping on validation accuracy
- Metrics reported: Accuracy, weighted F1, Precision, Recall

## 5. Comparison
The same protocol was also run with classical Fourier-Mellin representations and with a standard ResNet-18 baseline for comparison.