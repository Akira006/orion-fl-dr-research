# Project Orion — Client Sequencing in Federated Domain-Incremental Learning for DR

**Thesis:** *Client Sequencing Strategy in Federated Domain Incremental Learning for Diabetic Retinopathy Classification*
**Repository:** [Akira006/orion-fl-dr-research](https://github.com/Akira006/orion-fl-dr-research)
**Researcher:** Akira
**Pipeline version:** v3 (EfficientNetB0) · **Last updated:** 27 November 2026

> **Status:** the 16 EfficientNetB0 v3 notebooks are built and pass a code-level smoke test (dummy 64 px data,
> `weights=None`). **They have not been run on the real data yet, so this README has no v3 results.**
> MobileNetV2 notebooks are still **pre-v3** and will be converted after EfficientNetB0 is confirmed to train
> properly. See [§11 Status & roadmap](#11-status--roadmap).

---

## Table of contents

1. [Overview](#1-overview)
2. [Why sequential FL (CWT) and not FedAvg](#2-why-sequential-fl-cwt-and-not-fedavg)
3. [Research questions](#3-research-questions)
4. [Datasets & splits](#4-datasets--splits)
5. [Experiment design](#5-experiment-design)
6. [Methods](#6-methods)
7. [Locked configuration (v3)](#7-locked-configuration-v3)
8. [Evaluation & outputs](#8-evaluation--outputs)
9. [Repository structure](#9-repository-structure)
10. [How to run](#10-how-to-run)
11. [Status & roadmap](#11-status--roadmap)
12. [Known limitations & fairness notes](#12-known-limitations--fairness-notes)
13. [Changelog (v1 → v3)](#13-changelog-v1--v3)
14. [References](#14-references)

---

## 1. Overview

Five-class diabetic retinopathy (DR) grading — `["No DR", "Mild", "Moderate", "Severe", "Proliferative"]` —
across three public datasets, each treated as one federated client / domain: **DDR**, **EyePACS**, and **APTOS 2019**.

The project studies how the **order in which clients train** affects convergence, per-client performance and
**catastrophic forgetting** under **sequential federated learning (Cyclic Weight Transfer, CWT)**. It also tests
whether **Domain-Adversarial Neural Networks (DANN)** reduce the domain shift between clients in that setting.

Three setups are compared with the same backbone (EfficientNetB0), the same head and the same data splits:

| Setup | What it is |
|---|---|
| **Centralized** | Conventional deep learning on the pooled data (reference point) |
| **Sequential FL** | CWT through 3 clients, all **6 permutations** of client order |
| **Sequential FL + DANN** | Same as above, plus a domain classifier behind a Gradient Reversal Layer |

---

## 2. Why sequential FL (CWT) and not FedAvg

In FedAvg every client starts each round from the same global weights, trains in parallel, and the server takes a
weighted average. A weighted sum is commutative, so **client order has no mathematical effect** in FedAvg — a study
about client sequencing cannot be done with it.

In **Cyclic Weight Transfer** (Chang et al., 2018; Sheller et al., 2020) the weights are passed like a relay:
client B continues from client A's weights, client C continues from B's, and there is **no averaging**.
The order inside a round is the same for every round. Order now matters, so order effects and forgetting of earlier
clients can be measured. This pivot was approved by the advisor.

```
Round r:   w ──► [Client 1] ──► [Client 2] ──► [Client 3] ──► w'   (w' starts round r+1)
                 local train     local train     local train
                 eval on all     eval on all     eval on all        ← intra-round forgetting trace
```

---

## 3. Research questions

1. Does **client order** change final performance and convergence in sequential FL? Which patterns are shared across
   the 6 permutations and which differ?
2. How much does each client **forget** (peak vs. final per-client validation accuracy), and does that depend on its
   position in the sequence?
3. How does sequential FL compare with **centralized** training on pooled data?
4. Does **DANN** reduce domain shift (domain classifier near chance) and does that help or hurt DR grading?
5. Supporting: how large is the **cross-domain gap** between datasets, and which **DANN components** matter (ablation)?

---

## 4. Datasets & splits

### 4.1 Balanced NPZ files (v3 input)

| Client | Dataset | Images | File |
|---|---|---|---|
| 0 | DDR | 3,729 | `balanced/ddr_balanced.npz` |
| 1 | EyePACS | 8,581 | `balanced/eyepacs_balanced.npz` |
| 2 | APTOS 2019 | 1,858 | `balanced/aptos_balanced.npz` |
| | **Total** | **14,168** | |

- Keys `images` / `labels` (the loader also accepts `X` / `y`), images **224 × 224 × 3, float32 in [0, 1]**.
- Files live on Google Drive (`/content/drive/MyDrive/S-Class/Orion/OrionFL/balanced/`) and are **not** in this repo
  (`*.npz` is git-ignored).
- `src/dataset/npz/orion_dr_224.npz` (3,662 uint8 images, imbalanced — likely the original APTOS 2019) is a
  leftover from earlier work and is **not used by v3**.

### 4.2 Input range — the most dangerous silent failure

| Backbone | What the model expects | What the pipeline does |
|---|---|---|
| **EfficientNetB0** (Keras) | 0–255; `Rescaling(1/255)` + ImageNet normalization are **inside** the model | data × 255 (`to_effnet_range`, skipped if max > 1) |
| **MobileNetV2** | `preprocess_input` expects 0–255 and maps to −1..1 | **× 255 first, then** `preprocess_input` (planned for v3 MobileNet) |

Feeding 0–1 data to EfficientNetB0 was the main cause of the model collapse in earlier versions (a linear probe on
APTOS reached 0.557 accuracy with 0–1 input vs. 0.663 with 0–255 input).

### 4.3 Splits (fixed, `DATA_SPLIT_SEED = 42`)

**FL, FL+DANN, ablation, cross-domain:** per-client stratified 70 : 15 : 15.

| Client | Train | Val | Test |
|---|---|---|---|
| DDR | 2,610 | 559 | 560 |
| EyePACS | 6,006 | 1,287 | 1,288 |
| APTOS | 1,300 | 279 | 279 |
| **Global** (concatenated, order DDR → EyePACS → APTOS) | 9,916 | **2,125** | **2,127** |

Per-client metrics are read from the global arrays through `VAL_SLICES` / `TEST_SLICES`, so one `predict` call
covers all clients.

**Centralized:** the three datasets are pooled first, then split 70 : 15 : 15 stratified by label →
9,917 / 2,125 / 2,126. This is **not the same test set** as the FL test set — see
[§12](#12-known-limitations--fairness-notes).

The split seed never changes; only the training seed varies (§6.6).

---

## 5. Experiment design

### 5.1 Client sequences (3! = 6)

| Seq | Order | Code |
|---|---|---|
| 1 | DDR → EyePACS → APTOS | `ddreyeapt` |
| 2 | DDR → APTOS → EyePACS | `ddrapteye` |
| 3 | EyePACS → DDR → APTOS | `eyeddrapt` |
| 4 | EyePACS → APTOS → DDR | `eyeaptddr` |
| 5 | APTOS → DDR → EyePACS | `aptddreye` |
| 6 | APTOS → EyePACS → DDR | `apteyeddr` |

The old heuristic strategies (order by loss or by size, ascending/descending) are **dropped**; the study now covers
every permutation and looks for patterns across them.

### 5.2 Notebooks (EfficientNetB0, v3 — `notebooks/Sequential_v3/EfficientNetB0/`)

The notebooks with the same names under `notebooks/Multiclient/EfficientNetB0/` are the older v2 versions and write to
the **same** `results/Sequential/...` folders, so running them would overwrite v3 results.

| Group | Notebook(s) | Seeds | Output folder (`EXPERIMENT_NAME`) |
|---|---|---|---|
| Centralized | `exp0_centralized_baseline_efficientnetb0` | 3 | `exp0_centralized_baseline` |
| Sequential FL × 6 | `fl_seq{1..6}_{code}_efficientnetb0` | 3 each | `fl_seq{n}_{code}` |
| Sequential FL + DANN × 6 | `fldann_seq{1..6}_{code}_efficientnetb0` | 3 each | `fldann_seq{n}_{code}` |
| DANN ablation | `ablation_dann_components_efficientnetb0` | 1 (42) | `ablation_dann_components` |
| Cross-domain generalization | `cross_domain_generalization_efficientnetb0` | 1 (42) | `cross_domain_generalization` |
| Aggregator (run last, CPU is enough) | `aggregator_statistical_validation` | — | `_final_report/{MODEL_NAME}` |

**Ablation configs** (sequence 1 fixed, so only the DANN component changes):

| Name | `domain_loss_weight` | `lambda_gamma` |
|---|---|---|
| `no_dann` | 0.0 | 10 |
| `dann_weak` | 0.1 | 10 |
| `dann_standard` | 0.2 | 10 (= main FL+DANN config) |
| `dann_strong` | 0.5 | 10 |

**Cross-domain generalization:** three single-domain models (train on one dataset, two-stage, 20 + 20 epochs with
ES patience 5 on val macro-F1), each tested on all three test sets → 3 × 3 train-domain × test-domain matrices for
accuracy, macro-F1, QWK and AUC, plus an in-domain vs. average out-of-domain gap.

---

## 6. Methods

### 6.1 Model

```
Input 224×224×3 (0–255)
  → EfficientNetB0 (ImageNet, include_top=False, called with training=False)
  → GlobalAveragePooling2D → BatchNorm → Dropout 0.35
  → Dense 128 ReLU (L2 1e-4) → BatchNorm → Dropout 0.30        ← "feature" (FEATURE_DIM = HEAD_DIM = 128)
  → Dense 64 ReLU → Dropout 0.2 → Dense 5 softmax               ← label classifier
```

Centralized and FL use exactly this network. FL + DANN splits it at the 128-d feature into a feature extractor and
a label classifier, so the **label path is identical** in all three setups and the only difference is the domain branch.

### 6.2 Two-stage training

| Stage | FL / FL+DANN | Centralized | Backbone | LR (Adam, `clipnorm=1.0`) |
|---|---|---|---|---|
| 1 | rounds 1–5, 3 local epochs per client | up to 25 epochs | frozen | 5e-4 |
| 2 | rounds 6–50, 3 local epochs per client | up to 25 epochs | last 20 layers trainable | 1e-5 |

BatchNorm layers inside the backbone stay frozen in both stages.

### 6.3 Sequential FL loop (CWT)

For each round: pick stage → for each client in `SEQUENCE_ORDER`: load the previous client's weights,
reset the optimizer state, train 3 local epochs with that client's class weights, then evaluate on the **global
validation set** (all clients) to record the intra-round forgetting trace. The weights after the last client are the
round's global weights.

Engineering detail that matters for memory: the model is **built and compiled once per stage per seed** and reused
with `set_weights`; `reset_optimizer()` zeroes `optimizer.variables` and re-sets the learning rate (equivalent to a
fresh Adam per client). Rebuilding EfficientNet every client step leaked ~1.5 GB per seed.

### 6.4 DANN

```
feature (128-d) ──► label classifier ──► DR grade (5)
       └──► GRL(λ) ──► Dense 64 ReLU ──► Dropout 0.2 ──► Dense 3 softmax ──► domain (DDR / EyePACS / APTOS)
```

- Loss: $\mathcal{L} = \mathcal{L}_{label} + w_d \cdot \mathcal{L}_{domain}$ with $w_d$ = `DOMAIN_LOSS_WEIGHT` = 0.2.
  The GRL multiplies the gradient flowing back into the feature extractor by $-\lambda$, so the feature extractor
  receives $\nabla\mathcal{L}_{label} - w_d\,\lambda\,\nabla\mathcal{L}_{domain}$.
- λ is a **non-trainable variable** inside the GRL layer, updated with `set_lambda()` after `set_weights()`, so the
  model never has to be rebuilt.
- Schedule (Ganin et al., 2016): λ = 0 during warm-up (rounds 1–3), then
  $\lambda(r) = \frac{2}{1 + e^{-\gamma p}} - 1$, with $p = r / \text{FL\_ROUNDS}$, $\gamma = 10$.
  Note that $p$ uses the **upper bound** `FL_ROUNDS = 50`, not the number of rounds actually run:

  | Round | 1–3 | 4 | 5 | 6 | 8 | 10 | 15 | 20 | 30 | 50 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | λ | 0 | 0.380 | 0.462 | 0.537 | 0.664 | 0.762 | 0.905 | 0.964 | 0.995 | 1.000 |

- Each client's samples get its own domain label; Keras `class_weight` does not support multi-output models, so class
  weights are passed as `sample_weight` (label loss only).
- Domain evidence is logged as **balanced accuracy** of the domain classifier on the global validation set
  (chance = 1/3 regardless of client size).

### 6.5 Class imbalance

Per client (pooled set for centralized): `w = compute_class_weight("balanced") ** 0.5`, then normalized to mean 1
(`CLASS_WEIGHT_POWER = 0.5`). Full balanced weights were one cause of the earlier collapse onto the highest-weighted class.

### 6.6 Model selection, early stopping, seeds

- **Selection metric:** validation **macro-F1** (not accuracy) on the global validation set.
- **FL / FL+DANN:** best-round checkpoint by val macro-F1; ES patience 8, only allowed from round 8
  (`STAGE1_ROUNDS + 3`); the no-improvement counter is reset when stage 2 starts. For FL + DANN, best-checkpoint
  tracking is skipped during the 3 warm-up rounds.
- **Centralized:** per-stage `EarlyStopping(monitor="val_macro_f1", patience=5, restore_best_weights=True)` +
  `ReduceLROnPlateau(val_loss, factor 0.3, patience 2, min_lr 1e-7)`.
- **Training seeds:** `[42, 123, 2024]` → every main experiment reports mean ± std (sample std, ddof = 1).
  Per-step seed in FL = `seed * 10000 + round * 10 + position`, so shuffle/augmentation differ every step.
  The **representative seed** (best validation score) is used for the detailed figures.
- **Augmentation** (train only): `RandomFlip("horizontal")`, `RandomRotation(0.03)`, `RandomZoom(0.05)`.

---

## 7. Locked configuration (v3)

| Parameter | Value |
|---|---|
| `IMG_SIZE` | 224 × 224 × 3 |
| `BATCH_SIZE` / `EVAL_BATCH_SIZE` | 32 / 128 |
| `FL_ROUNDS` / `STAGE1_ROUNDS` | 50 (upper bound) / 5 |
| `EPOCHS_LOCAL_STAGE1` / `EPOCHS_LOCAL_STAGE2` | 3 / 3 |
| `LEARNING_RATE_STAGE1` / `LEARNING_RATE_STAGE2` | 5e-4 / 1e-5 (Adam, `clipnorm=1.0`) |
| `UNFREEZE_LAST_N_LAYERS` | 20 (backbone BatchNorm always frozen) |
| `SELECTION_METRIC` | `macro_f1` |
| `ES_PATIENCE` / `ES_MIN_ROUNDS` | 8 / 8 |
| `CLASS_WEIGHT_POWER` | 0.5 |
| `HEAD_DIM` = `FEATURE_DIM` | 128 |
| `TRAINING_SEEDS` / `DATA_SPLIT_SEED` | [42, 123, 2024] / 42 |
| `DOMAIN_LOSS_WEIGHT` / `LAMBDA_GAMMA` / `DANN_WARMUP_ROUNDS` | 0.2 / 10 / 3 |
| Centralized `EPOCHS_STAGE1/2`, ES patience | 25 / 25, 5 per stage |
| Runtime | Google Colab Pro+, A100 GPU, High-RAM · TF 2.20 / Keras 3 |

---

## 8. Evaluation & outputs

### 8.1 Metrics

Accuracy, macro precision / recall / F1, **Quadratic Weighted Kappa** (`cohen_kappa_score(weights="quadratic")`),
macro one-vs-rest AUC, per-class report, confusion matrix (with class names), per-client test metrics,
**forgetting** = peak − final per-client validation accuracy over rounds (representative seed), and for DANN the
domain balanced accuracy per round. Each experiment also logs a communication-cost estimate
(CWT: one model transfer per hop, `model_size × 3` per round).

### 8.2 Files per experiment

`results/Sequential/{EXPERIMENT_NAME}/{MODEL_NAME}/`

```
logs/
  per_seed_test_metrics.csv/.json        mean_std_summary.json
  baseline_summary_table.csv/.json       comparison_ready_baseline.json   ← read by the aggregator
  classification_report_test.txt/.json   per_class_metrics.json
  roc_auc_per_class.json                 confusion_matrix_values_test.json
  communication_cost.json
  # FL / FL+DANN only
  fl_round_logs_seed{42,123,2024}.json   fl_round_logs_representative_seed.json
  intra_round_history_representative_seed.json
  per_client_val_per_round_representative_seed.csv
  forgetting_metrics.json                per_client_test_metrics.json
  domain_accuracy_per_round.csv          # FL+DANN only
  # Centralized only
  per_dataset_test_metrics.json
figures/
  roc_curve.png  confusion_matrix.png
  global_training_curve_combined.png  per_client_convergence_forgetting.png   # FL / FL+DANN
  domain_accuracy_per_round.png                                               # FL+DANN
  training_curve_combined.png                                                 # Centralized
models/
  best_seed{N}.weights.npz               # git-ignored
```

Ablation writes `ablation_results_table.csv/.json`, `ablation_round_logs.json`, `ablation_comparison.png`.
Cross-domain writes `cross_domain_{accuracy,f1_macro,qwk,auc_macro}_matrix.csv`, `cross_domain_matrices.json`,
`domain_gap_summary.json`, `cross_domain_generalization_heatmap.png`.

### 8.3 Aggregator

`aggregator_statistical_validation` reads `comparison_ready_baseline.json` from every folder whose name starts with
`exp0_`, `fl_seq` or `fldann_seq` for one backbone (`MODEL_NAME` in CELL 1, `efficientnetb0` or `mobilenet`) and
writes to `results/Sequential/_final_report/{MODEL_NAME}/`:

- `master_comparison_table.csv`, `master_table_markdown.md` — mean ± std for accuracy, macro-F1, QWK, AUC
- `statistical_ttest_results.csv` — Welch's t-test on per-seed accuracy / macro-F1 / QWK for
  *Centralized vs FL (each sequence)* and *FL vs FL+DANN (same sequence)*
- `sequence_order_heatmap.png`, `forgetting_by_sequence.csv`
- `communication_cost_summary.csv`

With n = 3 seeds per group the tests have low power; report effect sizes (difference of means) alongside p-values.

---

## 9. Repository structure

```
orion-fl-dr-research/
├── README.md
├── requirements.txt
├── CLAUDE.md                        # working notes / rules for Claude Code
├── notebooks/
│   ├── Sequential_v3/
│   │   └── EfficientNetB0/          # v3 — 16 notebooks (incl. aggregator)  ← use these
│   └── Multiclient/                 # pre-v3 (v2) — kept for reference, do not use for new runs
│       ├── EfficientNetB0/          # superseded by Sequential_v3/EfficientNetB0
│       └── MobileNetV2/             # pre-v3 — to be converted to v3
├── results/
│   ├── Sequential/                  # v3 outputs (one folder per EXPERIMENT_NAME)
│   │   └── _final_report/{MODEL_NAME}/
│   └── MultiClient/                 # legacy FedAvg + loss/size-order runs, not comparable with v3
└── src/dataset/npz/                 # legacy file, not used by v3 (git-ignored)
```

Model weights (`results/**/models/`, `*.npz`, `*.h5`, `*.keras`) and datasets are git-ignored.

---

## 10. How to run

Use the notebooks in `notebooks/Sequential_v3/EfficientNetB0/`. All notebooks run on Colab (A100, High-RAM). Each one starts with `!nvidia-smi` / `!free -h`, mounts Drive and
asserts the dataset paths exist; the last cell shuts the runtime down after 60 s.

1. `exp0_centralized_baseline_efficientnetb0`
2. `fl_seq1_ddreyeapt_efficientnetb0` — **check the first 3–5 rounds before running anything else**: validation loss
   must fall below ln 5 ≈ 1.609 and predictions must not be a single class.
3. `fl_seq2` … `fl_seq6`
4. `fldann_seq1` … `fldann_seq6` (domain balanced accuracy should move toward 1/3 once λ > 0)
5. `ablation_dann_components_efficientnetb0`, `cross_domain_generalization_efficientnetb0`
6. `aggregator_statistical_validation` with `MODEL_NAME = "efficientnetb0"` (CPU runtime is enough)

Re-running a notebook overwrites its `results/Sequential/{EXPERIMENT_NAME}/{MODEL_NAME}/` folder.

---

## 11. Status & roadmap

| Item | Status |
|---|---|
| EfficientNetB0 v3 notebooks (16) | ✅ Built, smoke-tested on dummy data · ⏳ not yet run on real data |
| EfficientNetB0 v3 results | ⏳ None yet |
| MobileNetV2 notebooks (`notebooks/Multiclient/MobileNetV2/`) | ⚠️ Pre-v3: LR 1e-3 / 1e-6, ES patience 5, and `preprocess_input` applied directly to 0–1 data (missing × 255) |
| MobileNetV2 → v3 | ⏳ After EfficientNetB0 is confirmed healthy (`× 255` → `preprocess_input`, `MODEL_NAME = "mobilenet"`) |
| Aggregation, thesis Result & Discussion | ⏳ After all runs |

## Results

*No v3 results yet.* This section will be filled from `results/Sequential/_final_report/{MODEL_NAME}/` once the runs
are complete. Numbers from earlier versions (FedAvg, loss/size ordering, imbalanced data) are not comparable with v3
and were removed from this report; they remain in the git history and in `results/MultiClient/`.

---

## 12. Known limitations & fairness notes

- **Centralized test set ≠ FL test set.** Centralized splits the pooled data stratified by label only
  (test n = 2,126), while FL concatenates per-client splits (test n = 2,127). The samples, and the per-domain mix of
  the centralized test set, are different. Centralized vs FL numbers are therefore close but not strictly paired.
- **λ schedule depends on `FL_ROUNDS = 50`**, not on the rounds actually run; with early stopping around round 15–25,
  λ only reaches ~0.9–0.97, and it jumps from 0 to 0.38 at round 4 after warm-up.
- **ReduceLROnPlateau** is used only in the centralized notebook; FL uses a fixed LR per stage.
- **Forgetting** is measured on per-client validation **accuracy** of the representative seed only.
- **Ablation and cross-domain** use a single seed (42) to limit compute, so they show trends, not significance.
- Statistical tests use n = 3 seeds per group (low power). The aggregator compares Centralized vs FL and FL vs FL+DANN
  per sequence; it does not run an omnibus test across the six sequences.

---

## 13. Changelog (v1 → v3)

**v1 (May 2026, `results/MultiClient/`)** — FedAvg aggregation, client order by loss/size (asc/desc), original
imbalanced datasets, selection on accuracy, LR 1e-3 / 1e-6.

**v2** — pivot to sequential FL (CWT) with 6 permutations and balanced NPZ data; still LR 1e-3 / 1e-6, ES patience 5,
and suffered model collapse (loss ≈ ln 5, single-class predictions, domain accuracy stuck at 0.3413).

**v3 (current)** — fixes for every identified collapse cause:

- × 255 input for EfficientNetB0 (main root cause)
- LR 5e-4 / 1e-5 instead of 1e-3 / 1e-6
- selection and early stopping on macro-F1 instead of accuracy; ES cannot stop before stage 2 has run
- class weights softened (power 0.5, mean 1)
- same 128-d head for Centralized, FL and the DANN label path
- compile once per stage per seed + `reset_optimizer()`, λ as a GRL variable (fixes ~1.5 GB/seed memory leak, 3–8×
  faster per round)
- DANN class weights as `sample_weight`, 3-round λ = 0 warm-up, domain balanced accuracy
- QWK added; 3 training seeds with mean ± std; Welch t-test in the aggregator

---

## 14. References

1. Chang, K., Balachandar, N., Lam, C., Yi, D., Brown, J., Beers, A., Rosen, B., Rubin, D. L., & Kalpathy-Cramer, J.
   (2018). Distributed deep learning networks among institutions for medical imaging. *Journal of the American
   Medical Informatics Association, 25*(8), 945–954.
2. Sheller, M. J., Edwards, B., Reina, G. A., et al. (2020). Federated learning in medicine: facilitating
   multi-institutional collaborations without sharing patient data. *Scientific Reports, 10*, 12598.
3. McMahan, B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-efficient learning of
   deep networks from decentralized data. *AISTATS 2017*.
4. Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., & Lempitsky, V.
   (2016). Domain-adversarial training of neural networks. *Journal of Machine Learning Research, 17*(59), 1–35.
5. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML 2019*.
6. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear
   bottlenecks. *CVPR 2018*.
7. Chetoui, M., & Akhloufi, M. A. (2023). Federated learning for diabetic retinopathy detection using vision
   transformers. *BioMedInformatics, 3*(4). https://www.mdpi.com/2673-7426/3/4/58
8. Bhulakshmi, D., & Rajput, D. S. (2024). *(full citation to be completed)*
9. Mohan Raj, G., et al. (2024). Federated learning for diabetic retinopathy diagnosis: Enhancing accuracy and
   generalizability in under-resourced regions. *arXiv:2411.00869*. (Official code not released.)
10. Alanazi & Alanazi (2025). *(full citation to be completed)*
11. Datasets: DDR (Li et al., 2019); EyePACS — Kaggle Diabetic Retinopathy Detection (2015);
    APTOS 2019 Blindness Detection — Kaggle.

---

*Project Orion — Sequential Federated Learning for Diabetic Retinopathy Classification.*
