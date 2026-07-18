# Baseline policy

The assigned baseline is the fuzzy rank-based CNN ensemble reported by Manna et al. (2021). This repository does **not** redistribute the authors' code or claim an independent baseline reproduction.

The paper uses the baseline's published five-class SIPaKMeD values only for a descriptive comparison:

| Method | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Published fuzzy-rank ensemble | 95.43% | 95.34% | 95.38% | 95.36% |

A future controlled comparison should rerun both methods with the same image list, folds, preprocessing, and random seeds. If a baseline notebook is added later, place it under `baselines/manna2021/`, preserve the original license and attribution, and clearly label whether the code is official, adapted, or independently reimplemented.

Reference: A. Manna et al., "A fuzzy rank-based ensemble of CNN models for classification of cervical cytology," *Scientific Reports*, 2021.
