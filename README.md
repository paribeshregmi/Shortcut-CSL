# Shortcut Diffusion Training with Cumulative Self-Consistency Loss (ST-CSL)

This repository contains the **official PyTorch implementation** of the ICLR 2026 paper:

**Shortcut Diffusion Training with Cumulative Consistency Loss: An Optimal Control View**\
📄 OpenReview: [https://openreview.net/forum?id=cZqAk87Lu4](https://openreview.net/forum?id=cZqAk87Lu4)

---

## 🧠 Overview

Shortcut diffusion models aim to generate high-quality samples in very few steps, but often suffer from degraded performance as the number of shortcut steps increases. **ST-CSL** introduces a *Cumulative Self-Consistency Loss* to significantly improve few-step and one-step generation quality.

### ✨ This repository includes:

* **Baseline Shortcut Model (ST)**
* **Our method: ST-CSL**
* **Training and evaluation on CelebAHQ256**

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

Python **≥ 3.8** and a **CUDA-enabled GPU** are recommended.

---

## 🗂️ Dataset: CelebAHQ256

Download the dataset from:

[https://www.kaggle.com/datasets/denislukovnikov/celebahq256-images-only](https://www.kaggle.com/datasets/denislukovnikov/celebahq256-images-only)

Organize the dataset as follows:

```bash
./dataset/CelebAHQ256/train/
./dataset/CelebAHQ256/valid/
```

Each directory should contain **256 × 256 RGB images**.

---

## 🚀 Running the Code

### 🔹 1. Baseline: Shortcut Model (ST)

#### 🏋️ Training

```bash
python train.py --bootstrap_every 1 --train_type ST --ckpt_every 100 --epochs 300
```

#### 📊 Evaluation

```bash
python eval.py --train_type ST --shortcut_steps 1 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST --shortcut_steps 2 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST --shortcut_steps 4 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
```

---

### 🔹 2. Ours: ST-CSL

#### 🏋️ Training

```bash
python train.py --bootstrap_every 1 --train_type ST-CSL --ckpt_every 100 --epochs 300
```

#### 📊 Evaluation

```bash
python eval.py --train_type ST-CSL --shortcut_steps 1 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST-CSL --shortcut_steps 2 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST-CSL --shortcut_steps 4 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
```

---

## 🧪 Notes on B:K Ratio

* The **B:K ratio** is controlled via the `--bootstrap_every` flag.
* This ratio directly affects **few-step generation quality**.
* See paper for details on B:K ratio and how it impacts few-step generation performance.

---

## 📚 Code References

Parts of the implementation are adapted or modified from the following repositories:

* [https://github.com/kvfrans/shortcut-models](https://github.com/kvfrans/shortcut-models)
* [https://github.com/facebookresearch/DiT/](https://github.com/facebookresearch/DiT/)

We thank the authors for making their code publicly available.

## 📚 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{Regmi2026:ST-CSL,
title={Shortcut Diffusion Training with Cumulative Consistency Loss: An Optimal Control View},
author={Paribesh Regmi and Sandesh Ghimire and Rui Li},
booktitle={The Fourteenth International Conference on Learning Representations (ICLR)},
year={2026},
url={https://openreview.net/forum?id=cZqAk87Lu4}
}
```
---
