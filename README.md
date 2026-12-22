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
- Numerical verification and empirical evaluation across 25 benchmark tasks, separating mathematical correctness, functional geometry and predictive performance.

## Numerical validation

The manuscript reports **107 numerical verification checks**, all satisfying their specified tolerances.

Automatic differentiation is compared against central finite differences for the smoothed FESL penalty in six model–task settings:

| Predictor | Binary classification | Multiclass classification | Regression |
| --- | --- | --- | --- |
| MLP | Evaluated | Evaluated | Evaluated |
| KAN | Evaluated | Evaluated | Evaluated |

These checks support numerical correctness under the tested configurations; they do not establish universal optimization or generalization guarantees.

## Datasets

The study covers 25 benchmark tasks, including synthetic experiments, high-dimensional learning benchmarks and multi-omics classification.

The ten multi-omics datasets used in the functional geometry comparison are PRAD, ROSMAP, BRCA, LIHC, GS-BRCA, GS-COAD, GS-GBM, GS-LGG, GS-OV and Pan-cancer. MADELON is used in the competing-regularizer evaluation.

Dataset preparation, exact split manifests and experiment configurations are planned for the reproducibility release. Dataset providers' access and usage requirements apply.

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

