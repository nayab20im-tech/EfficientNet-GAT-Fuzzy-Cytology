# EfficientNet-B0 Region-Graph Attention with Fuzzy Confidence for Cervical Cytology

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-IEEE--style-red.svg)](paper/paper.pdf)

Official implementation and reproducibility repository for **“EfficientNet-B0 Region-Graph Attention Network with a Fuzzy Confidence Head for Five-Class Cervical Cytology Classification.”**

<p align="center">
  <img src="results/figures/architecture.png" width="100%" alt="EfficientNet-B0 GAT Fuzzy architecture">
</p>

## Overview

The method uses a single ImageNet-pretrained EfficientNet-B0 encoder, a learnable `1×1` projection, a five-node region graph, two graph attention layers, graph mean pooling, an MLP classifier, and a differentiable fuzzy confidence-and-separation head.

The five graph nodes represent the top-left, top-right, bottom-left, bottom-right, and global regions of the final projected feature map.

## Reported results

The executed stratified five-fold SIPaKMeD experiment produced:

| Metric | Mean |
|---|---:|
| Accuracy | **97.46%** |
| Macro precision | **97.48%** |
| Macro recall | **97.47%** |
| Macro F1 | **97.47%** |

These results are for the proposed architecture. The assigned fuzzy-rank ensemble's published 95.43% accuracy is used only as a descriptive literature baseline; it was not rerun in the uploaded notebook.

## Repository structure

```text
.
├── baselines/                  # Baseline citation and reproduction policy
├── configs/default.json       # Reproducible hyperparameters
├── docs/REPRODUCIBILITY.md    # Scope and release checklist
├── notebooks/                 # Executed Kaggle notebook
├── paper/                     # IEEE LaTeX source, PDF, and figures
├── results/
│   ├── figures/               # Paper-ready figures
│   └── reported/              # Metrics extracted from the executed notebook
├── src/                       # Modular dataset, model, and training code
├── train.py                   # Command-line five-fold training entry point
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Dataset

This repository does not redistribute SIPaKMeD. Download or attach an authorized copy and preserve this directory structure:

```text
sipakmed_5/
├── abnormal_Dyskeratotic/
├── abnormal_Koilocytotic/
├── benign_Metaplastic/
├── normal_Parabasal/
└── normal_Superficial_Intermediate/
```

The executed notebook found 4,049 isolated cell images.

## Run on Kaggle

The simplest reproducibility path is:

1. Open `notebooks/01_proposed_model_kaggle.ipynb` in Kaggle.
2. Enable a GPU accelerator.
3. Attach the SIPaKMeD five-class dataset.
4. Use **Save Version → Save & Run All**.
5. Download `/kaggle/working/enhanced_cnn_gat_fuzzy_results`.

## Run as Python modules

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py \
  --config configs/default.json \
  --dataset-root /path/to/sipakmed_5 \
  --output-dir outputs/experiment_01
```

## Baseline code decision

The main repository is about **the proposed architecture and its exact experiments**. Do not upload the previous paper's notebook merely to make the repository look larger.

Add baseline code only when it is either official and redistributable under its license, or an independently written reproduction that you actually ran. Keep it under a separate `baselines/` directory and never mix its outputs with the proposed method's outputs.

## Paper and code link

Repository URL:

`https://github.com/FatimaSohailCheema19/EfficientNet-GAT-Fuzzy-Cytology`

Suggested sentence at the end of the abstract:

```latex
The implementation and reproducibility materials are available at
\url{https://github.com/FatimaSohailCheema19/EfficientNet-GAT-Fuzzy-Cytology}.
```

Do not include the public URL in an anonymized or double-blind submission.

## Citation

```bibtex
@software{nasir2026efficientnetgatfuzzy,
  author  = {Nayab Nasir and Namra Noor and Fatima Sohail},
  title   = {EfficientNet-B0 Region-Graph Attention Network with a Fuzzy Confidence Head for Cervical Cytology Classification},
  year    = {2026},
  url     = {https://github.com/FatimaSohailCheema19/EfficientNet-GAT-Fuzzy-Cytology},
  version = {1.0.0}
}
```

## License and attribution

Code written for this project is released under the MIT License. Dataset files and third-party implementations remain governed by their original licenses. Cite the SIPaKMeD dataset, EfficientNet, GAT, Grad-CAM, PyTorch, and the assigned fuzzy-rank ensemble paper in academic use.
