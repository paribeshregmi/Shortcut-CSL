## Shortcut Diffusion with Cumulative Self-Consistency Loss (ST-CSL)

This repository contains the pytorch implementation of the ICLR 2026 paper:

**Enhancing Shortcut Models with Cumulative Self-Consistency Loss for One-Step Diffusion**
OpenReview link: https://openreview.net/forum?id=cZqAk87Lu4

---

## Overview

### This repository includes:
- Baseline Shortcut Model (ST)
- Our method: Shortcut + CSL (ST-CSL)
- Training and evaluation on CelebAHQ256

---

## Installation
```bash
pip install -r requirements.txt
```
Python >= 3.8 and a CUDA-enabled GPU are recommended.

## Dataset: CelebAHQ256

Download the dataset from:

https://www.kaggle.com/datasets/denislukovnikov/celebahq256-images-only

Organize the dataset as follows:
```bash
./dataset/CelebAHQ256/train/
./dataset/CelebAHQ256/valid/
```
Each folder should contain 256×256 images.


## Running the Code
### 1. Baseline: Shortcut Model (ST)

### Training

```bash
python train.py --bootstrap_every 1 --train_type ST --ckpt_every 100 --epochs 300
```

### Evaluation

```bash
python eval.py --train_type ST --shortcut_steps 1 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST --shortcut_steps 2 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST --shortcut_steps 4 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
```

### 2. Ours (ST-CSL)

### Training

```bash
python train.py --bootstrap_every 1 --train_type ST-CSL --ckpt_every 100 --epochs 300
```

### Evaluation

```bash
python eval.py --train_type ST-CSL --shortcut_steps 1 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST-CSL --shortcut_steps 2 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
python eval.py --train_type ST-CSL --shortcut_steps 4 --checkpoint_file model_DiT-B-2_epoch-300_bst-every-1.pt
```

**Note:** You can vary the B:K ratio by changing the value of *--bootstrap_every* flag. See paper for details on B:K ratio and how it impacts few-step generation performance.

## Citation

```bash
@inproceedings{Regmi2026:ST-CSL,
  title={Enhancing Shortcut Models with Cumulative Self-Consistency Loss for One-Step Diffusion},
  author={Regmi, Paribesh and Ghimire, Sandesh and Li, Rui},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=cZqAk87Lu4}
}
```


