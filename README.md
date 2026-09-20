# Invariant Image Classification using M-Transform and Deep Learning

**Academic Project** — September 2024 – January 2025  
Author: Abderrahmen Jedidi

## Project Overview

This project investigates scale and rotation invariant image classification by combining the **M-Transform** (log-polar mapping + FFT-based spectral analysis) with deep learning.

A complete computer vision pipeline was designed and implemented:
- Images are transformed into an M-Transform representation that is theoretically invariant to scale and rotation.
- A custom CNN was developed from scratch and trained on the transformed images.
- Performance was compared against a pretrained ResNet-18 baseline under identical conditions.

## Datasets Evaluated

- Caltech-101
- COIL-100
- AFHQ (Animal Faces-HQ)

## Key Contributions

- Design of a full M-Transform preprocessing pipeline for colour images
- Implementation and training of a custom CNN architecture (MCNN) adapted to the transformed domain
- Systematic comparison with a standard ResNet-18 baseline
- Evaluation using accuracy, F1-score, precision and recall

## Tools & Technologies

Python · PyTorch · NumPy · OpenCV · scikit-learn · FFT · CNNs

## Related Material

- Project presentation (slides)
- Experimental notebooks (training pipelines on Caltech-101 / COIL-100 / AFHQ)

---

*This repository serves as the public entry point for the project.*
