# Functional Elastic Net: Joint Feature-Spectral Regularization for High-Dimensional Nonlinear Learning

<p align="center">
  <strong>FESL — Functional Elastic Net</strong><br>
  A mathematical framework for nonlinear functional regularization
</p>

<p align="center">
  <a href="https://github.com/Mkhan143">Mukhtiar Khan</a><sup>1,2</sup>,
  Adil Shahzad<sup>1,2</sup>,
  Sarfraz Hussain<sup>1,2</sup>,
  Ruey-Feng Chang<sup>2,†</sup>,
  Yennun Huang<sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup> Research Center for Information Technology Innovation, Academia Sinica, Taiwan<br>
  <sup>2</sup> Taiwan International Graduate Program in Artificial Intelligence of Things, Academia Sinica and National Taiwan University, Taiwan<br>
  <sup>†</sup> Co-corresponding author &nbsp; <sup>*</sup> Corresponding author
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp; | &nbsp;
  <a href="#architecture-framework">Architecture</a> &nbsp; | &nbsp;
  <a href="#mathematical-framework">Method</a> &nbsp; | &nbsp;
  <a href="#main-contributions">Contributions</a> &nbsp; | &nbsp;
  <a href="#numerical-validation">Validation</a> &nbsp; | &nbsp;
  <a href="#datasets">Datasets</a> &nbsp; | &nbsp;
  <a href="#performance">Results</a> &nbsp; | &nbsp;
  <a href="#code-release">Code release</a> &nbsp; | &nbsp;
  <a href="#citation">Citation</a>
</p>

> **Release status:** Official research repository for FESL. The manuscript is in preparation for publication. Implementation and reproducibility materials will be added in a future release. No source code is currently distributed here.

## Overview

Derivative-based regularization extends classical coefficient shrinkage to nonlinear predictors by penalizing their sensitivity to input perturbations. However, coordinate sensitivity and total derivative energy alone do not fully characterize how sensitivity is distributed across functional directions.

**Functional Elastic Net (FESL)** jointly controls feature sensitivity and spectral complexity through a columnwise group norm and a squared nuclear norm of a derivative operator defined with respect to an input probability measure. The framework recovers classical Elastic Net for scalar affine predictors and distinguishes nonlinear derivative geometries with identical total derivative energy.

FESL is studied with multilayer perceptrons (MLPs) and Kolmogorov–Arnold networks (KANs) across classification and regression tasks.

## Architecture framework

<p align="center">
  <img src="FESL_user_framework.png" alt="Overall Functional Elastic Net framework" width="100%">
</p>

<p align="center"><em>Overall framework of Functional Elastic Net (FESL).</em></p>

## Mathematical framework

For a differentiable predictor $f$ and input probability measure $\\mu$, let $T_f$ denote the derivative operator mapping an input direction $v$ to the function $x \\mapsto J_f(x)v$ in the corresponding output-valued $L^2(\\mu)$ space.

The unsmoothed functional penalty has the form

$$
\\mathcal{R}(f)=\\lambda_1\\sum_{j=1}^{d}\\|T_f e_j\\|_{L^2(\\mu)}
+\\lambda_2\\|T_f\\|_*^2.
$$

Here, $e_j$ denotes a coordinate basis vector and the nonnegative coefficients control the two regularization components.

| Component | Role |
| --- | --- |
| Feature regularization | Controls coordinate-wise functional sensitivity through a columnwise group norm. |
| Spectral regularization | Controls the singular-value geometry of the derivative operator through a squared nuclear norm. |
| Reduced-Gram formulation | Enables exact computation for projection-based predictors without constructing the ambient Gram matrix. |
| Smoothed implementation | Supports numerical differentiation and optimization of the functional penalty. |

## Main contributions

- A joint feature-spectral regularization framework that recovers classical Elastic Net for scalar affine predictors.
- Geometric bounds, equality conditions and a variational representation of the functional regularizer.
- Exact unsmoothed minibatch bias decompositions and spectral-tail bounds, with analysis showing that smoothing can induce bias of either sign.
- An exact reduced-Gram formulation for projection-based predictors without changing their inference architecture.
- Numerical verification and empirical evaluation across 25 real-data benchmark tasks, separating mathematical correctness, functional geometry and predictive performance.

## Numerical validation

The manuscript reports **107 numerical verification checks**, all satisfying their specified tolerances.

Automatic differentiation is compared against central finite differences for the smoothed FESL penalty in six model–task settings:

| Predictor | Binary classification | Multiclass classification | Regression |
| --- | --- | --- | --- |
| MLP | Evaluated | Evaluated | Evaluated |
| KAN | Evaluated | Evaluated | Evaluated |

These checks support numerical correctness under the tested configurations; they do not establish universal optimization or generalization guarantees.

## Datasets

The study evaluates **25 real-data benchmark tasks**: 10 multi-omics, 8 tabular classification, 5 visual classification and 2 regression tasks. Synthetic diagnostics are separate. The following sequence follows the manuscript benchmark registry (Supplementary Appendix D). Click each dataset name to access its provider or upstream source.

### Multi-omics classification — initial benchmark suite

| Dataset (click to access) | Samples | Classes |
| --- | ---: | ---: |
| [PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD) | 250 | 2 |
| [ROSMAP](https://adknowledgeportal.synapse.org/) | 351 | 2 |
| [BRCA](https://github.com/txWang/MOGONET) | 875 | 5 |
| [LIHC](https://portal.gdc.cancer.gov/projects/TCGA-LIHC) | 354 | 2 |
| [GS-BRCA](https://huggingface.co/datasets/AIBIC/MLOmics/tree/main/Main_Dataset/Classification_datasets/GS-BRCA) | 671 | 5 |
| [GS-COAD](https://huggingface.co/datasets/AIBIC/MLOmics/tree/main/Main_Dataset/Classification_datasets/GS-COAD) | 260 | 4 |
| [GS-GBM](https://huggingface.co/datasets/AIBIC/MLOmics/tree/main/Main_Dataset/Classification_datasets/GS-GBM) | 244 | 5 |
| [GS-LGG](https://huggingface.co/datasets/AIBIC/MLOmics/tree/main/Main_Dataset/Classification_datasets/GS-LGG) | 247 | 3 |
| [GS-OV](https://huggingface.co/datasets/AIBIC/MLOmics/tree/main/Main_Dataset/Classification_datasets/GS-OV) | 284 | 4 |
| [Pan-cancer](https://huggingface.co/datasets/AIBIC/MLOmics/tree/main/Main_Dataset/Classification_datasets/Pan-cancer) | 8,314 | 32 |

The first four cohorts follow the [MOKAN study](https://github.com/hejingguang/MOKAN); their links lead to upstream data portals or a related prepared-data repository, not verified copies of the exact MOKAN matrices. The six remaining entries link directly to the [MLOmics classification directories](https://huggingface.co/datasets/AIBIC/MLOmics/tree/main/Main_Dataset/Classification_datasets). See the [MOKAN paper](https://doi.org/10.1109/JBHI.2025.3596817) and [MLOmics paper](https://doi.org/10.1038/s41597-025-05235-x) for provenance.

### EXP-18 — Low-dimensional tabular classification

| Dataset (click to access) | Samples | Classes |
| --- | ---: | ---: |
| [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) | 1,372 | 2 |
| [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) | 351 | 2 |

### EXP-19 — High-dimensional classification

| Dataset (click to access) | Samples | Classes |
| --- | ---: | ---: |
| [ARCENE](https://archive.ics.uci.edu/dataset/167/arcene) | 200 | 2 |
| [GISETTE](https://archive.ics.uci.edu/dataset/170/gisette) | 7,000 | 2 |
| [MADELON](https://archive.ics.uci.edu/dataset/171/madelon) | 2,600 | 2 |

### EXP-20 — Additional tabular classification

| Dataset (click to access) | Samples | Classes |
| --- | ---: | ---: |
| [HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | 10,299 | 6 |
| [ISOLET](https://archive.ics.uci.edu/dataset/54/isolet) | 7,797 | 26 |
| [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) | 4,601 | 2 |

### EXP-21 — Visual classification

| Dataset (click to access) | Samples | Classes |
| --- | ---: | ---: |
| [BreastMNIST](https://zenodo.org/records/5208230) | 780 | 2 |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | 60,000 | 10 |
| [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | 60,000 | 100 |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 70,000 | 10 |
| [MNIST](https://github.com/cvdfoundation/mnist) | 70,000 | 10 |

### EXP-22 — Scalar regression

| Dataset (click to access) | Samples | Classes |
| --- | ---: | ---: |
| [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) | 19,735 | Continuous |
| [Superconductivity](https://archive.ics.uci.edu/dataset/464/superconductivty+data) | 21,263 | Continuous |

### EXP-23 — Competing regularizers

This phase reuses four tasks: [MADELON](https://archive.ics.uci.edu/dataset/171/madelon), [MNIST](https://github.com/cvdfoundation/mnist), [Spambase](https://archive.ics.uci.edu/dataset/94/spambase), and [Superconductivity](https://archive.ics.uci.edu/dataset/464/superconductivty+data). Ten regularizer configurations are evaluated with three selected fits per task and configuration (120 selected evaluations). These are not four additional independent datasets.

### Synthetic diagnostics

Synthetic feature-recovery, subspace and sample-size diagnostics use generated data rather than external datasets. Generator code and configurations will be supplied with the implementation.

### Data preparation and access

Counts refer to the prepared cohorts in the manuscript, before boundary embargoes where applicable. ARCENE and MADELON use labeled challenge partitions. MNIST and Fashion-MNIST use flattened pixels; CIFAR-10, CIFAR-100 and BreastMNIST use frozen DINOv2 representations. Exact FESL split manifests, fitted transforms and preparation scripts are planned for the reproducibility release. Provider access, licensing and citation requirements apply; upstream data links do not establish identical historical preprocessing or split membership.

## Performance

### Held-out functional geometry and predictive performance

Mean changes across ten equally weighted multi-omics datasets, relative to the matched reference models:

| Predictor | Reduction in output-normalized spectral complexity | Macro-F1 improvement |
| --- | ---: | ---: |
| KAN | 63.68% | +0.46 percentage points |
| MLP | 13.52% | +1.50 percentage points |

### MADELON: competing regularizers

Selected test metrics (mean ± sample standard deviation, three repeats). Bold indicates the best displayed mean.

| Regularizer | F1 (%) ↑ | AUROC ↑ | AUPRC ↑ | NLL ↓ | Brier ↓ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 58.78 ± 3.29 | 0.6329 ± 0.0489 | 0.6363 ± 0.0479 | 0.6680 ± 0.0223 | 0.4751 ± 0.0208 | 0.0425 ± 0.0122 |
| Parameter L1 | 59.11 ± 3.42 | 0.6344 ± 0.0496 | 0.6397 ± 0.0477 | 0.6668 ± 0.0231 | 0.4741 ± 0.0215 | 0.0406 ± 0.0203 |
| Parameter L2 | 58.78 ± 3.29 | 0.6331 ± 0.0488 | 0.6371 ± 0.0467 | 0.6680 ± 0.0224 | 0.4752 ± 0.0210 | 0.0463 ± 0.0221 |
| Parameter EN | 62.22 ± 1.78 | 0.6788 ± 0.0288 | 0.6795 ± 0.0220 | 0.6438 ± 0.0104 | 0.4532 ± 0.0100 | 0.0357 ± 0.0274 |
| Dropout | 58.94 ± 3.00 | 0.6329 ± 0.0489 | 0.6362 ± 0.0481 | 0.6679 ± 0.0221 | 0.4750 ± 0.0207 | 0.0408 ± 0.0094 |
| Jacobian energy | 59.16 ± 3.62 | 0.6296 ± 0.0456 | 0.6300 ± 0.0414 | 0.6687 ± 0.0216 | 0.4757 ± 0.0203 | **0.0352 ± 0.0180** |
| Local nuclear | 58.94 ± 3.13 | 0.6319 ± 0.0470 | 0.6353 ± 0.0456 | 0.6676 ± 0.0223 | 0.4748 ± 0.0209 | 0.0385 ± 0.0197 |
| Feature-only | 62.91 ± 1.96 | 0.6850 ± 0.0263 | 0.6986 ± 0.0254 | 0.6340 ± 0.0126 | 0.4450 ± 0.0123 | 0.0475 ± 0.0181 |
| Spectral-only | 63.08 ± 3.23 | 0.6788 ± 0.0304 | 0.6860 ± 0.0227 | 0.6385 ± 0.0144 | 0.4488 ± 0.0140 | 0.0392 ± 0.0203 |
| **FESL** | **67.32 ± 0.53** | **0.7384 ± 0.0014** | **0.7494 ± 0.0102** | **0.5985 ± 0.0045** | **0.4127 ± 0.0026** | 0.0383 ± 0.0122 |

FESL achieves the best displayed mean on five of six MADELON metrics. Jacobian energy achieves the lowest mean ECE. These are manuscript-reported results, not an independent reproduction or evidence of universal superiority.

## Code release

- [x] Research project repository
- [ ] FESL implementation
- [ ] Mathematical verification scripts
- [ ] Dataset preparation and split manifests
- [ ] Training and evaluation configurations
- [ ] Reproduction instructions and supporting experimental evidence

Installation instructions and executable examples will be provided when the implementation is released.

## Citation

Bibliographic details, a paper link and a BibTeX entry will be provided when publicly available. The associated manuscript is titled *Functional Elastic Net: Joint Feature-Spectral Regularization for High-Dimensional Nonlinear Learning*.

## Related projects

- [AC-NLL](https://github.com/Mkhan143/AC-NLL)
- [ColonMamba](https://github.com/Mkhan143/ColonMamba)
- [AAPCNet](https://github.com/Mkhan143/AAPCNet)
- [ADPNet](https://github.com/Mkhan143/ADPNet)

## Contact

For research inquiries, contact [Mukhtiar Khan](https://github.com/Mkhan143) through GitHub.

