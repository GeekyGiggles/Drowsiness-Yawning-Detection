# Model Results and Evaluation

This folder documents the performance of the machine learning models evaluated for the Drowsiness (Yawning) Detection project.

## Model Performance

The following results were obtained on the cleaned held-out test dataset containing 1,421 images.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| HOG + Logistic Regression | 89.5% | 0.979 | 0.803 | 0.882 | 0.982 |
| HOG + SVM | 79.5% | 1.000 | 0.582 | 0.736 | 0.998 |
| HOG + Random Forest | 96.1% | 1.000 | 0.920 | 0.958 | 1.000 |
| Small CNN | **98.6%** | **1.000** | **0.971** | **0.985** | **1.000** |

## Best Performing Model

The custom CNN trained from scratch achieved the highest evaluated accuracy of **98.6%**.

Additional evaluation:
- Brier Score: 0.015
- Expected Calibration Error: 0.056
- 95% Cluster-bootstrap confidence interval: 95.5%–99.9%

## Evaluation Techniques

- Confusion Matrix
- ROC Curve
- Training and Validation Loss
- Training and Validation Accuracy
- Calibration Analysis
- Cluster-bootstrap Confidence Intervals
- McNemar Statistical Test
- Occlusion Sensitivity Analysis

## Vision Transformer Experiments

The notebook includes six Vision Transformer architectures:

- ViT-Tiny
- DeiT-Tiny
- Swin-Tiny
- CaiT-XXS24
- ConViT-Tiny
- PVTv2-B0

These experiments and ensemble approaches are implemented but have not yet been executed. Their results will be added after training and evaluation.

## Note

All reported metrics correspond to the experiments documented in the project report. Results should be interpreted in the context of the dataset's limited number of independent image clusters.
