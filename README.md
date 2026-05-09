# Dental X-Ray Detection

End-to-end deep learning pipelines for dental OPG X-ray disease classification, built as versioned Jupyter notebooks from baseline to production-focused training.

This repository contains multiple notebook versions that show model evolution, data handling improvements, and stronger imbalance handling strategies.

## Project Goal

Build a robust classifier for dental OPG X-ray images that predicts disease categories with transfer learning, proper evaluation, and deployment-ready exports.

## Included Notebooks

- `dental_V1.ipynb`: TensorFlow/Keras baseline pipeline with Kaggle dataset download, augmentation, transfer learning, evaluation, Grad-CAM, and model export.
- `dental_V2.ipynb`: PyTorch migration with EfficientNet-B3, balanced augmentation workflow, TorchMetrics, Grad-CAM, and export pipeline.
- `dental_V3.ipynb`: Refined PyTorch production notebook (similar structure to V2) with quick-test and summary-focused flow.
- `dental_V4.ipynb`: Production-style PyTorch fine-tuning pipeline with two-phase training (warm-up + full fine-tune), Drive-based dataset fetch, manual inference, and deployment loading section.
- `dental_V5.ipynb`: Advanced production pipeline adding Focal Loss, WeightedRandomSampler, per-class augmentation strength, NaN-safe training, and lower backbone LR strategy.

## Dataset and Class Variants

The notebooks target different class sets depending on experiment version:

- V1 (Kaggle radiography segmentation/classification workflow):
	- Cavity
	- Fillings
	- Impacted Tooth
	- Implant
	- Normal
- V2/V3 (Kaggle OPG dataset workflow):
	- Healthy Teeth
	- Caries
	- Impacted Teeth
	- Broken Down Crown Root
	- Infection
	- Fractured Teeth
- V4/V5 (Drive-hosted production split):
	- BDC-BDR
	- Caries
	- Healthy Teeth
	- Impacted teeth

Important: class folder names must match notebook `CLASS_NAMES` exactly.

## Full Stack Explanation (What, Why, When, Where)

### 1) Core Frameworks

- TensorFlow/Keras (V1)
	- What: model training stack in the first baseline pipeline.
	- Why: fast baseline creation, strong transfer learning primitives, simple callbacks.
	- When: used in early experiments for stable first results.
	- Where: `dental_V1.ipynb`.

- PyTorch + TorchVision + timm (V2-V5)
	- What: main training stack for later versions.
	- Why: granular control over training loops, easier research customization, strong model zoo support.
	- When: used after baseline to improve flexibility and production control.
	- Where: `dental_V2.ipynb`, `dental_V3.ipynb`, `dental_V4.ipynb`, `dental_V5.ipynb`.

### 2) Backbone Model

- EfficientNet-B3
	- What: pre-trained CNN backbone (ImageNet weights).
	- Why: strong accuracy/efficiency trade-off for medical-style image classification.
	- When: used across all versions as the primary transfer learning architecture.
	- Where: model definition sections in all notebooks.

### 3) Data Processing and Augmentation

- Albumentations (V1), TorchVision transforms (V2-V5)
	- What: image transformations for robustness.
	- Why: reduce overfitting and improve generalization under class imbalance.
	- When: applied during training set preparation.
	- Where: augmentation sections (`Data Augmentation`, `Data Transforms & Augmentation`).

- WeightedRandomSampler (V2/V3 and strongly in V5)
	- What: sampler that rebalances class sampling frequency.
	- Why: minority classes appear less often in natural distribution; sampling helps stabilize learning.
	- When: during DataLoader construction.
	- Where: data split and loader construction sections.

### 4) Loss and Optimization

- CrossEntropyLoss (baseline) and Focal Loss (V5)
	- What: classification objectives.
	- Why:
		- CrossEntropy is a standard baseline.
		- Focal Loss emphasizes hard/misclassified examples and helps minority classes.
	- When: used in training step each batch.
	- Where: training setup sections (`Training Setup`, `Focal Loss`).

- Adam/AdamW style optimization with weight decay
	- What: optimizer and L2 regularization.
	- Why: smooth convergence and better generalization.
	- When: throughout training and fine-tuning phases.
	- Where: training utility/setup sections.

### 5) Training Strategy

- Two-phase training (head warm-up then backbone fine-tuning)
	- What: first train classifier head with frozen backbone, then unfreeze deeper layers.
	- Why: prevents unstable early updates to pre-trained features and improves final accuracy.
	- When: V1 and especially V4/V5.
	- Where: `Phase 1` and `Phase 2` sections.

- Early stopping, learning-rate scheduling, checkpointing
	- What: control and safety utilities.
	- Why: avoid overfitting, recover best weights, improve training efficiency.
	- When: every epoch.
	- Where: callbacks/utilities/training loop sections.

### 6) Evaluation and Explainability

- Metrics and reports (accuracy, F1, confusion matrix, classification report, AUROC)
	- What: quantitative performance checks.
	- Why: class imbalance requires more than just accuracy.
	- When: post-training on validation/test.
	- Where: evaluation sections.

- Grad-CAM
	- What: heatmap-based visual explanation.
	- Why: helps verify model attention regions in medical images.
	- When: after loading trained/best model.
	- Where: `Grad-CAM Visualisation` sections.

### 7) Export and Deployment

- Exported model artifacts (`.pth`, TorchScript `.pt`, Keras formats)
	- What: serializable files for inference deployment.
	- Why: reproducible loading in production/inference environments.
	- When: after final training or best-checkpoint selection.
	- Where: `Model Export`, `Load & Use Saved Model`, `Production Inference Engine` sections.

## Typical Notebook Workflow

Most versions follow this sequence:

1. Configuration (paths, classes, hyperparameters)
2. Environment setup (library install, GPU check)
3. Dataset acquisition (Kaggle or Google Drive)
4. Data discovery and EDA
5. Train/Val/Test split
6. Augmentation and balancing
7. Model definition (EfficientNet-B3 + custom head)
8. Training setup (loss, optimizer, metrics, callbacks)
9. Train (phase 1 and optionally phase 2)
10. Evaluate and inspect confusion matrix/report
11. Explainability (Grad-CAM)
12. Export model and test inference

## Which Notebook Should You Use?

- Use `dental_V1.ipynb` if you want the TensorFlow/Keras baseline.
- Use `dental_V2.ipynb` or `dental_V3.ipynb` for PyTorch flow with Kaggle-style dataset pipeline.
- Use `dental_V4.ipynb` for a clean production-oriented PyTorch fine-tuning structure.
- Use `dental_V5.ipynb` for the most advanced imbalance-handling strategy (recommended default in this repo).

## Environment Requirements

Recommended:

- Python 3.9+
- NVIDIA GPU (optional but strongly recommended)
- Jupyter Notebook or Google Colab

Common libraries used across notebooks:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- pillow
- opencv-python-headless
- tqdm
- torch
- torchvision
- torchmetrics
- timm (V4/V5)
- tensorflow (V1)
- albumentations (mainly V1)
- gdown (Drive download in V4/V5)

## Quick Start

1. Open one notebook version (recommended: `dental_V5.ipynb`).
2. Edit the configuration cell first:
	 - dataset source/path
	 - class names
	 - hyperparameters
	 - `COLAB` or `IS_COLAB` toggle
3. Run cells top-to-bottom.
4. Inspect final summary and exported model files.

## Output Artifacts (Typical)

Depending on notebook version, outputs include:

- best checkpoint weights (`best_dental_model.pth` or equivalent)
- final model weights (`dental_model_final.pth` or equivalent)
- scripted/exported model (`dental_model_scripted.pt` or Keras export)
- training curves
- confusion matrix and classification report
- Grad-CAM visualizations

## Notes for Reproducibility

- Keep random seed fixed (`SEED = 42` in most versions).
- Keep class naming consistent with dataset folders.
- Re-run from top if config or dataset path changes.
- Do not mix class sets from different notebook versions without updating config and split logic.

## Suggested Next Improvements

- Add a single unified `requirements.txt` for all versions.
- Add a lightweight inference script (`predict.py`) outside notebooks.
- Add model comparison table with final metrics from each notebook version.
- Add Docker and API serving step (FastAPI/Flask + TorchScript).