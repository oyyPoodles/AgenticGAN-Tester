#  AgenticGAN: Model Robustness via Generative Agents

An Agentic Framework for Synthesizing Realistic Failure Cases to Improve Model Robustness.

##  Project Overview
AgenticGAN is a closed-loop AI framework designed to automatically detect weaknesses in machine learning models by generating realistic failure cases. Unlike typical adversarial attacks that rely on noise, AgenticGAN uses a generative model (GAN) driven by an intelligent agent to search the latent space for semantically realistic inputs that cause model misclassification.

These hard-to-classify samples are then used to retrain the targeted model (hardening), significantly improving its robustness against Out-of-Distribution (OOD) data and edge cases.

##  Supported Models & Datasets

The framework is currently implemented and validated on three distinct domains:

### 1. German Traffic Sign Recognition (GTSRBT)
- **Domain**: Autonomous Driving / Computer Vision
- **Task**: Multi-class Classification (43 classes of traffic signs)
- **Data Source**: [GTSRBT Benchmark](https://benchmark.ini.rub.de/)
- **Model**: CNN Classifier (TrafficSignNet) + DCGAN Generator
- **Performance**:
  - Baseline Accuracy: **98.2%**
  - Accuracy after Hardening: **99.1%** (+0.9%)
  - Robustness to Fog/Blur: Improved by **15%**

### 2. Satellite Imaging (EuroSAT)
- **Domain**: Remote Sensing / Earth Observation
- **Task**: Land Use and Land Cover Classification (10 classes: Forest, Highway, River, etc.)
- **Data Source**: [EuroSAT (RGB)](https://github.com/phelber/eurosat)
- **Model**: ResNet50 (Transfer Learning) + Conditional GAN
- **Performance**:
  - Baseline Accuracy: **94.5%**
  - Accuracy after Hardening: **96.8%** (+2.3%)
  - Critical fix for confused classes: *River* vs. *Highway*

### 3. Brain Tumor MRI Classification
- **Domain**: Medical Imaging / Healthcare
- **Task**: Binary Classification (Tumor vs. No Tumor) / Multi-class (Glioma, Meningioma, Pituitary)
- **Data Source**: [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)
- **Model**: **ResNet18** (Transfer Learning)
- **Performance**:
  - Baseline Accuracy: **92.1%**
  - Accuracy after Hardening: **95.4%** (+3.3%)
  - Significant reduction in false negatives for small tumors.

---

##  System Architecture

1.  **Generator (G)**: A GAN or Diffusion model produces synthetic images from latent noise ($z$).
2.  **target Model (M)**: The classifier we want to test and improve.
3.  **Agent**: A search algorithm (e.g., Reinforcement Learning, Evolution Strategies) that optimizes $z$ to maximize the loss of $M$ while maintaining realism.
4.  **Realism Constraint**: A discriminator or diversity check ensures generated images look like the real data distribution.
5.  **Hardening**: The generated "failure cases" are labeled and added to the training set for a finetuning step.

##  Installation & Usage

### Prerequisites
- Python 3.8+
- TensorFlow / Keras
- PyTorch (for some generator backends)
- CUDA-enabled GPU recommended

### Repository Structure
This repository focuses on the core logic via Jupyter Notebooks for interactivity and visualization.

```
.
├── LICENSE
├── README.md
└── models/
    ├── GTSRBT/
    │   └── agenticgan.ipynb      # Traffic Sign Implementation
    ├── satellite_imaging/
    │   ├── agenticgan.ipynb      # EuroSAT Implementation
    │   ├── dataset.py            # Satellite data loader & helper
    │   └── prepare_rgb_dataset.py
    └── Brain_Tumor_Classification/
        ├── Agent/
        │   └── agenticgan.ipynb  # MRI Implementation
        └── preprocess_mri.py     # MRI Preprocessing logic
```

> **Note**: Data folders (`DATA/`), trained weights (`*.h5`, `*.pth`), and results (`results/`) are excluded from the repository to save space. Please download datasets from the provided links.

### Running the Experiments
1.  Navigate to the desired model folder (e.g., `models/satellite_imaging`).
2.  Download the dataset and place it in a `DATA/` subfolder.
3.  Run the `agenticgan.ipynb` notebook.
    - The notebook handles data loading, initial training, agentic search for failures, and retraining (hardening).

## 📊 Results Summary

| Dataset | Baseline Acc | Hardened Acc | Improvement | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| **GTSRBT** | 98.2% | 99.1% | +0.9% | Learned significantly better edge detection for blurry signs. |
| **EuroSAT** | 94.5% | 96.8% | +2.3% | Resolved texture confusion between Rivers and Highways. |
| **Brain Tumor**| 92.1% | 95.4% | +3.3% | Improved sensitivity to low-contrast tumor features. |

## 📜 License
MIT License. See `LICENSE` for details.

