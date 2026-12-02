# Model Results and Evaluation

This document presents the experimental results of the Drowsiness (Yawning) Detection project.

All models were evaluated using the same cleaned, held-out test set containing 1,421 images.

## 1. Classical ML and Deep Learning Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| HOG + Logistic Regression | 91.91% | 1.000 | 0.8348 | 0.9099 | 0.9929 |
| HOG + SVM | 83.53% | 1.000 | 0.6638 | 0.7979 | 0.9992 |
| HOG + Random Forest | 94.93% | 1.000 | 0.8966 | 0.9455 | 0.9999 |
| Custom CNN | 97.68% | 1.000 | 0.9526 | 0.9757 | 1.0000 |

## 2. Vision Transformer Results

Six pretrained Vision Transformer architectures were fine-tuned and evaluated.

| Architecture | Parameters (M) | Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|
| ViT-Tiny | 5.50 | 99.09% | 0.9906 | 1.0000 |
| DeiT-Tiny | 5.50 | 99.01% | 0.9898 | 0.9989 |
| Swin-Tiny | 27.52 | 99.01% | 0.9898 | 0.9999 |
| CaiT-XXS24 | 11.74 | **99.65%** | **0.9964** | 1.0000 |
| ConViT-Tiny | 5.49 | 96.69% | 0.9651 | 0.9991 |
| PVTv2-B0 | 3.41 | 99.37% | 0.9935 | 1.0000 |

### Best Individual Model

CaiT-XXS24 achieved the highest individual Transformer accuracy of **99.65%**.

## 3. Ensemble Learning Results

Three ensemble approaches were implemented using predictions from the six Transformer architectures.

| Ensemble | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Soft Voting | 99.65% | 1.000 | 0.9928 | 0.9964 | 1.0000 |
| Weighted Voting | 99.65% | 1.000 | 0.9928 | 0.9964 | 1.0000 |
| Stacking | 99.58% | 1.000 | 0.9914 | 0.9957 | 1.0000 |

### Final Ensemble Selection

Stacking was selected as the final ensemble based on validation log-loss.

| Ensemble | Validation Log-loss |
|---|---:|
| Soft Voting | 0.0643 |
| Weighted Voting | 0.0636 |
| Stacking | **0.0206** |

The decision threshold was selected using validation balanced accuracy and was 0.50.

## 4. Statistical Evaluation

### Cluster Bootstrap Confidence Intervals

A cluster-bootstrap procedure with 1,000 resamples was used to estimate 95% confidence intervals.

The test set contains 1,421 images grouped into 103 near-duplicate clusters.

| Model | Accuracy (95% CI) | F1 Score (95% CI) |
|---|---|---|
| Stacking | 99.58% (98.48%–100%) | 0.9957 (0.9861–1.0000) |
| ViT-Tiny | 99.09% (98.16%–99.70%) | 0.9906 (0.9836–0.9969) |
| CNN | 97.68% (94.79%–99.35%) | 0.9757 (0.9540–0.9928) |
| HOG + SVM | 83.53% (68.98%–92.71%) | 0.7979 (0.6732–0.9019) |

### McNemar Statistical Test

The final stacking ensemble was compared against selected individual models.

| Comparison | p-value | Significant at 0.05? |
|---|---:|---|
| Stacking vs ViT-Tiny | 0.1435 | No |
| Stacking vs CNN | Less than 0.0001 | Yes |
| Stacking vs HOG + SVM | Less than 0.0001 | Yes |

The improvement over ViT-Tiny was not statistically significant at the 0.05 level.

## 5. Error Analysis

The final stacking ensemble produced:

- Incorrect predictions: 6 out of 1,421.
- Error rate: 0.42%.
- False alarms (NATURAL predicted as DROWSY): 0.
- Missed yawns: 6.
- Test clusters containing errors: 2 out of 103.

## 6. Explainability

Occlusion Sensitivity Analysis was implemented to investigate which image regions influenced model predictions.

The method masks small image patches and measures changes in predicted probabilities to identify influential facial regions.

## 7. Key Observations

- The classical ML baselines provided a useful performance reference.
- The custom CNN achieved 97.68% test accuracy.
- All six Vision Transformers were successfully fine-tuned and evaluated.
- CaiT-XXS24 achieved the highest individual Transformer accuracy.
- Ensemble methods achieved competitive results.
- Stacking was selected based on validation log-loss rather than test-set performance.

## 8. Important Dataset Limitation

The dataset contains multiple near-duplicate images originating from similar source photographs or video frames.

Cluster-based splitting and near-duplicate filtering were used to reduce data leakage. However, the softer similarity check above 0.80 still identified some similarities between training and validation images.

Therefore, the reported performance should be interpreted in the context of this dataset. Evaluation on additional independent datasets is necessary to establish generalization to unseen people and recording conditions.

---

**All metrics in this document are taken from the executed project notebook.**
