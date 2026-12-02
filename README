# Drowsiness (Yawning) Detection using Deep Learning and Vision Transformers

A comparative study of Classical Machine Learning, Convolutional Neural Networks (CNNs), and six pretrained Vision Transformer architectures for detecting yawning from facial images.

## Project Overview

This project focuses on binary yawning detection using 48 × 48 grayscale facial images.

The objective is to classify facial images into two categories:

- **NATURAL:** Normal facial expression.
- **DROWSY:** Yawning facial expression.

The project investigates whether pretrained Vision Transformers can outperform traditional machine learning models and CNNs on a relatively small facial image dataset.

## Dataset

The original dataset contains 7,342 grayscale facial images.

| Property | Details |
|---|---|
| Original images | 7,342 |
| Image dimensions | 48 × 48 |
| Image format | PNG |
| Color mode | Grayscale |
| Classes | NATURAL, DROWSY |
| Images after cleaning | 7,079 |

### Final Dataset Split

| Split | NATURAL | DROWSY | Total |
|---|---:|---:|---:|
| Training | 2,661 | 2,230 | 4,891 |
| Validation | 384 | 383 | 767 |
| Testing | 725 | 696 | 1,421 |

### Data Cleaning and Leakage Prevention

The dataset was inspected for:
- Corrupted and unreadable images.
- Blank and low-contrast images.
- Exact duplicate images.
- Near-duplicate images.
- Potentially incorrect labels.

Near-duplicates were identified using image correlation, including horizontally flipped images.

A cluster-based splitting strategy was used to keep near-duplicate images together and reduce data leakage.

- 201 exact duplicates were removed.
- 62 test images identified as near-duplicates of training images were removed.
- The final test set contains 1,421 images across 103 near-duplicate clusters.

## Methodology

The project follows an end-to-end machine learning pipeline:

1. Dataset exploration and statistical analysis.
2. Image quality inspection and cleaning.
3. Exact and near-duplicate detection.
4. Cluster-based train-validation splitting.
5. CLAHE contrast enhancement and ablation.
6. Image normalization and data augmentation.
7. HOG feature extraction.
8. Classical ML model training.
9. CNN and Vision Transformer fine-tuning.
10. Ensemble learning and model evaluation.
11. Statistical testing and explainability.

## Models Implemented

### 1. Classical Machine Learning

Histogram of Oriented Gradients (HOG) was used for feature extraction.

The following classifiers were trained and evaluated:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest

### 2. Convolutional Neural Network

A custom VGG-style CNN was developed and trained from scratch.

Architecture components:
- Convolutional layers
- Batch Normalization
- ReLU activation
- Max Pooling
- Global Average Pooling
- Dropout
- Fully Connected Output Layer

### 3. Vision Transformers

Six pretrained architectures were fine-tuned using ImageNet weights:

| Architecture | Model Family |
|---|---|
| ViT-Tiny | Vision Transformer |
| DeiT-Tiny | Data-efficient Vision Transformer |
| Swin-Tiny | Hierarchical Vision Transformer |
| CaiT-XXS24 | Class-Attention Transformer |
| ConViT-Tiny | Convolutional Vision Transformer |
| PVTv2-B0 | Pyramid Vision Transformer |

The original 48 × 48 grayscale images were resized to 112 × 112 and converted to three channels for Transformer inputs.

### 4. Ensemble Learning

Three ensemble approaches were implemented using the six Transformer models:

- Soft Voting
- Weighted Voting
- Stacking

The final ensemble was selected using validation log-loss.

## Results

All models were evaluated on the same held-out test set of 1,421 images.

| Model | Test Accuracy |
|---|---:|
| HOG + Logistic Regression | 91.91% |
| HOG + SVM | 83.53% |
| HOG + Random Forest | 94.93% |
| Custom CNN | 97.68% |
| ViT-Tiny | 99.09% |
| DeiT-Tiny | 99.01% |
| Swin-Tiny | 99.01% |
| **CaiT-XXS24** | **99.65%** |
| ConViT-Tiny | 96.69% |
| PVTv2-B0 | 99.37% |
| Soft Voting | 99.65% |
| Weighted Voting | 99.65% |
| Stacking | 99.58% |

**Best individual Transformer:** CaiT-XXS24 achieved 99.65% test accuracy.

**Final selected ensemble:** Stacking, selected using validation log-loss.

Detailed evaluation metrics and statistical analysis are available in [`results/README.md`](results/README.md).

## Evaluation and Explainability

The project includes:

- Accuracy, Precision, Recall and F1 Score.
- Balanced Accuracy and ROC-AUC.
- Brier Score and Expected Calibration Error.
- Confusion Matrix and ROC Curve.
- Cluster-bootstrap 95% confidence intervals.
- McNemar statistical significance testing.
- Error analysis.
- Occlusion Sensitivity Analysis.

## Technologies Used

- Python
- Google Colab
- PyTorch
- TIMM
- Scikit-learn
- OpenCV
- NumPy
- Pandas
- SciPy
- Matplotlib
- Pillow

## Repository Structure

```text
Drowsiness-Yawning-Detection/
│
├── README.md
├── requirements.txt
├── .gitignore
├── dataset.zip
├── drowsiness_transformers_colab.ipynb
│
└── results/
    └── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/GeekyGiggles/Drowsiness-Yawning-Detection.git
cd Drowsiness-Yawning-Detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Open the Notebook

Open `drowsiness_transformers_colab.ipynb` in Google Colab.

### 4. Dataset Setup

Upload `dataset.zip` when prompted by the notebook, or configure the dataset path according to the notebook instructions.

### 5. Select Runtime

A GPU runtime is recommended for training the CNN and Vision Transformers.

## Future Scope

- Evaluate the models on additional external datasets.
- Improve generalization across different lighting conditions and facial variations.
- Explore real-time yawning detection.
- Develop a deployable drowsiness monitoring application.
- Investigate further ensemble and model optimization techniques.

## Acknowledgements

Developed as an academic machine learning project at Thapar Institute of Engineering & Technology.

**Note:** This project is intended for academic experimentation and research. It is not a certified driver-safety system.
