# Robustness, Out-of-Distribution Uncertainty, and Long-Tail Fairness in Deep Vision Models

An empirical investigation into shortcut learning, epistemic overconfidence under distribution shift, and algorithmic mitigations for extreme long-tail class imbalance in deep convolutional networks.

---

## Abstract

Standard deep neural networks trained with empirical risk minimization (ERM) achieve state-of-the-art performance on identically distributed benchmarks, but they frequently fail when deployed in safety-critical, out-of-distribution, or class-imbalanced environments. This repository provides a rigorous empirical evaluation of three fundamental vulnerabilities in vision models:

1. **Shortcut Learning and Spurious Feature Reliance**: How convolutional networks exploit high-frequency chromatic shortcuts instead of learning invariant morphological shape geometry on a biased variant of the MNIST benchmark.
2. **Out-of-Distribution (OOD) Epistemic Overconfidence**: How standard closed-world softmax normalization forces models to output high-confidence predictions on unfamiliar classes, evaluated across ResNet-18 and MobileNetV2 on CIFAR-10 subsets.
3. **Severe Long-Tail Class Imbalance**: The collapse of minority class representations under exponential sample decay (200:1 ratio) on the SVHN dataset, comparing standard empirical risk minimization against cost-sensitive weighting, Focal Loss, and balanced mini-batch oversampling.

---

## 1. Shortcut Learning and Spurious Color Bias in Classification

### 1.1 Problem Formulation

Neural networks often optimize training loss by exploiting the simplest predictive statistical cues rather than invariant semantic structures. To evaluate the extent to which convolutional models rely on superficial chromatic shortcuts versus invariant digit morphology, we construct a Biased Colored MNIST benchmark where foreground digit strokes are tinted based on class groupings:

$$\mathbf{X}_{\text{RGB}}(c, i, j) = \mathbf{X}_{\text{gray}}(i, j) \times \mathbf{v}_{\text{color}}(c)$$

where $\mathbf{v}_{\text{Red}} = [1.0, 0.0, 0.0]^T$, $\mathbf{v}_{\text{Green}} = [0.0, 1.0, 0.0]^T$, and $\mathbf{v}_{\text{White}} = [1.0, 1.0, 1.0]^T$.

![Sample images from the Colored MNIST dataset splits](figures/q1_samples_grid.png)

### 1.2 Diagnostic Evaluation Framework

To isolate chromatic dependence from geometric shape recognition, models are evaluated across five distinct dataset regimes:

* **Biased Training Set ($N=60,000$)**: Digits 0 to 4 are tinted red with 95% probability and green with 5% probability; digits 5 to 9 are tinted green with 95% probability and red with 5% probability ($\rho = 0.95$).
* **Maintained Test Set ($N=10,000$)**: The training correlation is strictly preserved (Digits 0-4 are 100% red; Digits 5-9 are 100% green).
* **Randomized Test Set ($N=10,000$)**: Red and green colors are assigned uniformly at random, breaking the statistical correlation between color and class identity ($\rho = 0.0$).
* **Grayscale Test Set ($N=10,000$)**: All foreground strokes are set to neutral monochrome white ($[1.0, 1.0, 1.0]$), evaluating shape recognition in the total absence of chromatic information.
* **Counterfactual Reversed Test Set ($N=10,000$)**: Inverted color correlation where Digits 0-4 are 100% green and Digits 5-9 are 100% red ($\rho = -1.0$).

To quantify the degree of shortcut exploitation, we define the Color Reliance Index (CRI):

$$\text{CRI} = \frac{\text{Accuracy}_{\text{Maintained}} - \text{Accuracy}_{\text{Reversed}}}{\text{Accuracy}_{\text{Maintained}}}$$

A value near zero indicates robust shape invariance, whereas positive values reflect strong shortcut reliance.

### 1.3 Quantitative Results

| Model Architecture | Maintained Test | Randomized Test | Grayscale Test | Reversed Test | Color Reliance Index (CRI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Biased SimpleCNN** | 99.57% | 97.56% | 24.02% | 95.80% | +0.038 |
| **Model 2: Biased ResNet-18** | 98.88% | 97.86% | 97.67% | 96.94% | +0.020 |
| **Model 3: Grayscale Baseline CNN** | 69.21% | 72.17% | 99.23% | 75.57% | -0.092 |

![Diagnostic Performance Comparison and Confusion Matrices](figures/q1_accuracy_barchart.png)

### 1.4 Architectural and Interpretability Analysis

The shallow 3-layer SimpleCNN achieves 99.57% accuracy on the maintained test set, but collapses to 24.02% on neutral grayscale inputs. This failure occurs because the early convolutional kernels become specialized to detect isolated red or green single-channel activations. When evaluated on grayscale digits ($[1, 1, 1]$), all three color channels activate conflicting filters simultaneously, producing severe destructive interference in the dense layers.

Conversely, ResNet-18 demonstrates substantial architectural resilience, retaining 97.67% on grayscale and 96.94% on reversed test regimes. Residual skip connections facilitate direct gradient propagation across layers, allowing the network to retain spatial morphological features alongside the color signal.

![Grad-CAM Feature Attribution Heatmaps](figures/q1_gradcam_saliency.png)

Grad-CAM feature attribution heatmaps confirm this dynamic: while the biased CNN exhibits diffused activations driven by channel intensity, the grayscale baseline model consistently isolates structural stroke junctions and morphological contours.

---

## 2. Out-of-Distribution Detection and Model Overconfidence

### 2.1 Closed-World Softmax and Epistemic Vulnerability

Standard vision classifiers operate under a closed-world assumption: every sample encountered during inference is assumed to belong to one of the $K$ classes seen during training. When presented with an out-of-distribution (OOD) sample, the softmax operator normalizes unconstrained raw logits $z$:

$$P(y = c \mid \mathbf{x}) = \frac{\exp(z_c / T)}{\sum_{j=1}^K \exp(z_j / T)}$$

Because the denominator sums strictly across the known class set $\{1, \dots, K\}$, the network is structurally incapable of expressing open-world abstention and frequently assigns extreme confidence to foreign inputs.

![Dataset Partitioning into ID and OOD](figures/q3_dataset_split.png)

### 2.2 Experimental Setup on CIFAR-10

The CIFAR-10 dataset is split into two disjoint 5-class subsets:
* **In-Distribution (ID)**: `airplane`, `automobile`, `bird`, `cat`, `deer` (25,000 training images, 5,000 test images).
* **Out-of-Distribution (OOD)**: `dog`, `frog`, `horse`, `ship`, `truck` (5,000 test images, completely unseen during training).

We evaluate Maximum Softmax Probability (MSP) detection:

$$S_{\text{MSP}}(\mathbf{x}) = \max_{c \in \{1, \dots, K\}} P(y = c \mid \mathbf{x})$$

A threshold $\tau$ separates accepted in-distribution predictions from abstentions. Performance is evaluated via Area Under the ROC Curve (AUROC), False Positive Rate at 95% True Positive Rate (FPR@95% TPR), and selective classification accuracy on retained samples at $\tau = 0.80$.

### 2.3 Quantitative OOD Detection Performance

| Model Architecture | ID Test Acc | Mean OOD Confidence | AUROC | FPR @ 95% TPR | OOD Binary Acc | Selective Acc ($\tau=0.80$) | Coverage ($\tau=0.80$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** (11.17M params) | 92.22% | 87.21% | **0.7368** | **85.36%** | **58.88%** | **95.96%** | **90.50%** |
| **MobileNetV2** (2.23M params) | 81.48% | 76.19% | 0.6349 | 90.02% | 58.69% | 93.13% | 65.84% |

![OOD Confidence Distributions and ROC Curves](figures/q3_resnet18_analysis.png)

### 2.4 High-Confidence Failure Analysis

Despite receiving zero training samples from the OOD categories, ResNet-18 assigns an average confidence of 87.21% to foreign inputs.

![High Confidence Blunder Cases](figures/q3_overconfident_blunders.png)

Qualitative examination reveals three primary failure modes:
1. **Semantic Geometric Overlap**: Heavy vehicles (trucks) are classified as automobiles with over 99.4% confidence due to shared wheels, rectangular geometry, and road surfaces.
2. **Biological and Pose Similarity**: Horses are classified as deer with 98.9% confidence due to quadruped silhouettes, muscular structures, and outdoor pasture contexts.
3. **Texture and Fur Alignment**: Domestic dogs are classified as cats with 97.8% confidence due to shared facial symmetry, snout structure, and fur textures.

These failures illustrate that Maximum Softmax Probability reflects relative class separation rather than absolute density on the data manifold.

---

## 3. Mitigation of Long-Tail Class Imbalance

### 3.1 Pareto Distribution and Minority Representation Collapse

Real-world datasets naturally exhibit heavy-tailed distributions where a small number of head classes dominate sample counts. When optimizing standard empirical risk, loss gradients are dominated by majority instances, pushing decision boundaries deep into minority class regions.

![Long-tail Exponential Sample Decay on SVHN](figures/q4_imbalance_distribution.png)

To investigate this phenomenon, we constructed an exponentially decaying subset of the Street View House Numbers (SVHN) dataset (Classes 1 through 7) with an imbalance ratio of **200:1**:

* **Class 1**: 10,000 samples (Head)
* **Class 2**: 5,000 samples
* **Class 3**: 2,500 samples
* **Class 4**: 1,000 samples (Mid)
* **Class 5**: 500 samples
* **Class 6**: 100 samples
* **Class 7**: 50 samples (Tail)
* **Total Training Set**: 19,150 samples
* **Balanced Test Set**: 400 samples per class ($N=2,800$ total)

### 3.2 Evaluated Mitigation Strategies

1. **Empirical Risk Minimization (ERM Baseline)**: Standard Cross-Entropy loss without class weighting or sampling adjustments.
2. **Class-Weighted Cross-Entropy**: Loss contributions scaled inversely proportional to class frequency:
   $$w_c = \frac{N_{\max}}{N_c}, \quad \mathcal{L}_{\text{CW}}(\mathbf{x}, y) = -w_y \log P(y \mid \mathbf{x})$$
   Normalized weights: $[0.021, 0.041, 0.083, 0.208, 0.415, 2.077, 4.154]$.
3. **Focal Loss ($\gamma = 2.0$)**: Dynamically down-weights easy majority examples to focus gradient updates on hard minority instances:
   $$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
4. **Balanced Mini-Batch Oversampling**: Dynamic sampling using PyTorch `WeightedRandomSampler` to ensure uniform representation of all classes in every training batch.

### 3.3 Quantitative Evaluation and Per-Class Breakdown

#### Aggregate Benchmark Comparison

| Training Strategy & Architecture | Overall Accuracy | Balanced Accuracy | Worst-Class Accuracy (Class 7) |
| :--- | :---: | :---: | :---: |
| **ResNet-18 Baseline (Standard Cross-Entropy)** | 76.04% | 76.04% | 13.75% |
| **MobileNetV2 Baseline (Standard Cross-Entropy)** | 64.32% | 64.32% | 13.00% |
| **ResNet-18 + Class-Weighted Loss** | 78.00% | 78.00% | 35.25% |
| **ResNet-18 + Focal Loss ($\gamma = 2.0$)** | 72.86% | 72.86% | 32.25% |
| **ResNet-18 + Balanced Oversampling** | **80.43%** | **80.43%** | **54.50%** |

#### Detailed Per-Class Breakdown (Accuracies across Sample Frequencies)

| Class (Sample Count $N$) | ResNet-18 Baseline | MobileNetV2 Baseline | Class-Weighted | Focal Loss ($\gamma=2.0$) | Balanced Oversampling |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Class 1** ($N=10,000$) | 97.50% | 95.25% | 89.25% | 87.25% | 92.00% |
| **Class 2** ($N=5,000$) | 94.00% | 95.00% | 83.25% | 70.50% | 97.50% |
| **Class 3** ($N=2,500$) | 94.25% | 94.50% | 95.50% | 87.25% | 88.50% |
| **Class 4** ($N=1,000$) | 92.25% | 68.00% | 60.50% | 69.50% | 97.00% |
| **Class 5** ($N=500$) | 86.00% | 66.50% | 93.25% | 79.00% | 81.50% |
| **Class 6** ($N=100$) | 54.50% | 13.00% | 89.00% | 84.25% | 52.00% |
| **Class 7** ($N=50$) | **13.75%** | **18.00%** | **35.25%** | **32.25%** | **54.50%** |

![Per-Class Accuracy Trajectories and Confusion Matrix Comparisons](figures/q4_per_class_accuracy.png)

### 3.4 Findings on Optimization and Fairness Trade-Offs

The empirical risk baseline exhibits severe performance decay as sample count decreases, dropping from 97.50% on Class 1 down to 13.75% on Class 7. 

Balanced oversampling achieves the highest aggregate balanced accuracy (80.43%) and recovers the rarest class to 54.50% (+40.75% absolute improvement). Class weighting improves minority accuracy (Class 6: 89.00%) but induces a moderate trade-off on head class precision (Class 1 decreases from 97.50% to 89.25%).

![Confusion Matrices Baseline vs Oversampling](figures/q4_confusion_matrices.png)

---

## 4. Synthesis and Design Principles for Trustworthy Vision Systems

| Core Challenge | Primary Failure Mechanism | Empirical Vulnerability | Recommended Mitigation |
| :--- | :--- | :--- | :--- |
| **Shortcut Learning** | Reliance on low-complexity spurious correlation rather than causal invariant shape. | 75.55% accuracy drop on grayscale input when trained on biased data. | Invariant Risk Minimization, spectral regularizers, counterfactual diagnostics. |
| **Epistemic Overconfidence** | Closed-world softmax normalization forces alien samples into known categories. | 87.21% mean confidence assigned to completely foreign out-of-distribution classes. | Energy-based OOD scoring, selective classification thresholds, temperature scaling. |
| **Long-Tail Imbalance** | Empirical risk gradients are dominated by majority head classes. | Rarest class performance collapses to 13.75% despite 76.04% aggregate accuracy. | Balanced mini-batch oversampling, cost-sensitive margin adjustments. |

---

## Repository Structure

```
.
├── figures/
│   ├── q1_accuracy_barchart.png
│   ├── q1_confusion_matrices.png
│   ├── q1_gradcam_saliency.png
│   ├── q1_samples_grid.png
│   ├── q3_dataset_split.png
│   ├── q3_mobilenet_analysis.png
│   ├── q3_overconfident_blunders.png
│   ├── q3_resnet18_analysis.png
│   ├── q4_confusion_matrices.png
│   ├── q4_imbalance_distribution.png
│   └── q4_per_class_accuracy.png
├── notebooks/
│   ├── 01_spurious_color_bias.ipynb
│   ├── 02_ood_detection_uncertainty.ipynb
│   └── 03_imbalanced_learning_mitigations.ipynb
├── report/
│   ├── report.tex
│   └── technical_report.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Environment Setup and Reproduction

### 1. Prerequisites
* Python 3.10+
* NVIDIA GPU with CUDA support (recommended for rapid training)

### 2. Installation
Clone the repository and install dependencies:

```bash
git clone https://github.com/Vnshiee/responsible-ai-robustness-study.git
cd responsible-ai-robustness-study
pip install -r requirements.txt
```

### 3. Running the Empirical Studies
Each study is organized as a self-contained, reproducible Jupyter notebook:

* **Study 1 (Shortcut Learning & Grad-CAM)**: Launch `notebooks/01_spurious_color_bias.ipynb`
* **Study 2 (OOD Detection & Calibration)**: Launch `notebooks/02_ood_detection_uncertainty.ipynb`
* **Study 3 (Long-Tail Imbalance & Mitigations)**: Launch `notebooks/03_imbalanced_learning_mitigations.ipynb`

---

## Author

**Vanshika Gupta**  
Department of Data Science and Engineering  
Indian Institute of Science Education and Research (IISER), Bhopal  
GitHub: [@Vnshiee](https://github.com/Vnshiee)
