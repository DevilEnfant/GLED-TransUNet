<p align="center">
  <img src="fig/LOGO.png" width="100%">
</p>

<div align="left">

# Learning to Segment Branches of Xanthoceras sorbifolium Trees for Spring Pruning

<a href="https://orcid.org/0009-0006-7011-3504">Yucheng Wang</a><sup>1,2</sup>,
<a href="https://orcid.org/0009-0002-5528-7291">Shiyu Mi</a><sup>1,2</sup>,
<a href="https://orcid.org/0000-0002-5061-2510">Fang Li</a><sup>1,2</sup>,
<a href="https://orcid.org/0009-0008-5680-264X">Tongxuan Fu</a><sup>1,2</sup>,
<a href="https://orcid.org/0000-0002-6942-8457">Jianjun He</a><sup>1,2,*</sup>

<sup>1</sup> College of Information and Communication Engineering, Dalian Minzu University, Dalian, China

<sup>2</sup> SEAC Key Laboratory of Big Data Applied Technology, Dalian Minzu University, Dalian, China

[![Paper](https://img.shields.io/badge/Paper-Learning%20to%20Segment%20Branches%20of%20Xanthoceras%20sorbifolium%20Trees%20for%20Spring%20Pruning-b31b1b?style=flat-square&logo=readthedocs&logoColor=white)](https://www.sciencedirect.com/science/article/pii/S2772375526010555?via%3Dihub)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](#environment)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#environment)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?style=flat-square&logo=nvidia&logoColor=white)](#environment)

</div>

Official PyTorch implementation of **GLED-TransUNet**, a hierarchical branch semantic segmentation framework for spring pruning of *Xanthoceras sorbifolium*. This repository provides the 512 × 512 full-model configuration with GLFB, LEG-G, and LEG-S enabled.

## ❤️Abstract

Accurate tree-structure perception for spring pruning of *Xanthoceras sorbifolium* requires pixel-level segmentation of the trunk, scaffold branches, and lateral branches at different hierarchical levels. This task is challenging because slender and interlaced branches occupy small image regions, shallow depth of field introduces defocus blur at branch boundaries, and a large depth of field retains distracting ground textures, distant branches, and shadows. We propose GLED-TransUNet, a hierarchical branch segmentation framework that introduces a Local Edge Guide (LEG) to enhance contour responses in skip connections and a Global-Local Fusion Bottleneck (GLFB) to integrate Transformer context with fine-grained convolutional features. We also construct XSPBS-2K, containing 2060 images with pixel-level annotations for trunk, scaffold branch, first-order lateral branch, and second-order lateral branch. On XSPBS-2K, GLED-TransUNet achieves 70.79% mP, 72.39% mR, 57.24% mIoU, and 71.46% mDice at an input resolution of 512 × 512, outperforming representative CNN, CNN-Transformer, and Transformer segmentation models. The results indicate that combining global structural context, local detail, and boundary priors can improve hierarchical branch segmentation in complex orchard scenes, providing a reliable perceptual basis for subsequent tree-structure analysis.

## 🩷Method Pipeline

<p align="center">
  <img src="fig/Pipeline.png" width="100%">
</p>

## 🧡Results

### Overall comparison

| Pub. | Method | mP | mR | mIoU | mDice | mSR | mclDice | Params | GFLOPs | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CVPR’17 | PSPNet | 36.59 | 18.71 | 16.09 | 22.97 | 44.99 | 46.07 | 49M | 369 | 95.1 |
| NeurIPS’21 | SegFormer | 40.15 | 23.59 | 19.86 | 27.59 | 31.76 | 31.53 | 4M | 16 | 296.9 |
| ECCV’24 | Semantic-SAM | 43.44 | 42.34 | 31.02 | 42.62 | 44.91 | 42.82 | 38M | 130 | 40.3 |
| ICLR’23 | SeaFormer | 46.39 | 35.33 | 29.31 | 39.50 | 35.49 | 40.22 | 4M | 2 | 146.5 |
| ECCV’18 | DeepLabv3+ | 49.45 | 38.48 | 31.73 | 41.04 | 37.34 | 38.27 | 5M | 34 | 324.4 |
| CVPR’25 | SegMAN | 53.81 | 48.93 | 40.54 | 51.23 | 52.55 | 54.22 | 29M | 48 | 24.1 |
| MIA’24 | TransUNet | 58.82 | 51.49 | 42.21 | 53.59 | 60.01 | 57.36 | 106M | 336 | 59.3 |
| AAAI’23 | AFFormer | 60.22 | 53.62 | 42.56 | 55.36 | 59.89 | 61.53 | 2M | 6 | 110.1 |
| AAAI’25 | MaskViM | 63.05 | 53.81 | 44.08 | 55.90 | 57.63 | 60.15 | 61M | 567 | 34.5 |
| ATECH | **GLED-TransUNet** | **70.79** | **72.39** | **57.24** | **71.46** | **76.68** | **73.15** | 120M | 418 | 40.2 |

### Class-wise comparison

Each cell reports **P / R / Dice / IoU** (%). T, SB, FLB, and SLB denote trunk, scaffold branch, first-order lateral branch, and second-order lateral branch, respectively.

| Method | T | SB | FLB | SLB |
| :--- | ---: | ---: | ---: | ---: |
| PSPNet | 77.63 / 58.32 / 66.60 / 49.93 | 53.16 / 16.48 / 25.16 / 14.39 | 15.55 / 0.05 / 0.10 / 0.05 | 0.00 / 0.00 / 0.00 / 0.00 |
| SegFormer | 81.23 / 62.74 / 70.80 / 54.80 | 52.61 / 31.60 / 39.48 / 24.60 | 26.75 / 0.03 / 0.06 / 0.03 | 0.00 / 0.00 / 0.00 / 0.00 |
| Semantic-SAM | 76.98 / 74.08 / 75.50 / 60.64 | 64.75 / 59.65 / 62.10 / 45.03 | 22.28 / 29.67 / 25.45 / 14.58 | 9.78 / 5.96 / 7.41 / 3.85 |
| SeaFormer | 84.14 / 75.29 / 79.47 / 65.93 | 62.63 / 49.28 / 55.16 / 38.08 | 38.80 / 16.73 / 23.38 / 13.24 | 0.00 / 0.00 / 0.00 / 0.00 |
| DeepLabv3+ | 85.59 / 81.43 / 83.46 / 71.61 | 63.35 / 61.11 / 62.21 / 45.15 | 48.86 / 11.39 / 18.48 / 10.18 | 0.00 / 0.00 / 0.00 / 0.00 |
| SegMAN | 90.44 / 79.60 / 84.68 / 73.43 | 77.51 / 70.41 / 73.79 / 58.47 | 47.27 / 45.69 / 46.47 / 30.26 | 0.00 / 0.00 / 0.00 / 0.00 |
| TransUNet | 86.24 / 81.37 / 83.73 / 72.01 | 63.67 / 67.93 / 65.72 / 49.62 | 44.85 / 41.86 / 43.30 / 32.89 | 40.53 / 14.79 / 21.63 / 14.32 |
| AFFormer | 85.78 / 88.93 / 87.33 / 77.50 | 69.09 / 67.20 / 68.13 / 51.66 | 47.71 / 45.27 / 46.46 / 30.26 | 38.31 / 13.08 / 19.50 / 10.80 |
| MaskViM | 88.64 / 85.90 / 87.25 / 77.38 | 76.89 / 70.72 / 73.68 / 58.32 | 51.13 / 52.02 / 51.57 / 34.74 | 35.52 / 6.59 / 11.11 / 5.88 |
| **GLED-TransUNet** | 87.93 / 87.23 / 87.58 / 77.90 | 84.33 / 78.03 / 81.06 / 68.15 | 54.90 / 60.11 / 57.39 / 40.24 | 55.99 / 64.19 / 59.81 / 42.66 |

### Branch-hierarchy completeness

Each cell reports **P / R / Dice / IoU** (%) on the corresponding ground-truth branch-hierarchy subset.

| Method | T & SB | T & SB & FLB | T & SB & FLB & SLB |
| :--- | ---: | ---: | ---: |
| PSPNet | 70.31 / 33.57 / 44.16 / 29.85 | 43.17 / 26.41 / 31.49 / 22.48 | 47.20 / 18.02 / 21.16 / 14.96 |
| SegFormer | 69.97 / 40.89 / 51.11 / 36.04 | 67.36 / 33.11 / 38.63 / 28.07 | 30.91 / 24.47 / 26.12 / 18.96 |
| Semantic-SAM | 72.90 / 63.15 / 67.62 / 51.31 | 59.25 / 55.68 / 57.30 / 42.84 | 49.25 / 47.33 / 43.75 / 30.98 |
| SeaFormer | 77.92 / 60.84 / 68.25 / 52.90 | 64.53 / 48.92 / 54.60 / 40.94 | 42.65 / 33.29 / 35.92 / 25.65 |
| DeepLabv3+ | 78.71 / 66.41 / 72.01 / 57.03 | 70.65 / 51.83 / 54.98 / 43.20 | 44.33 / 39.34 / 39.25 / 29.97 |
| SegMAN | 85.78 / 70.76 / 77.54 / 65.06 | 72.54 / 64.41 / 68.23 / 55.06 | 51.98 / 47.53 / 48.54 / 37.25 |
| TransUNet | 77.55 / 76.62 / 76.96 / 62.90 | 66.75 / 59.77 / 61.76 / 46.45 | 59.32 / 59.24 / 56.11 / 44.73 |
| AFFormer | 78.17 / 73.29 / 75.56 / 61.91 | 70.52 / 68.12 / 69.10 / 54.90 | 59.37 / 54.50 / 55.26 / 42.62 |
| MaskViM | 84.16 / 75.82 / 79.77 / 66.54 | 72.10 / 64.53 / 68.11 / 55.69 | 62.33 / 54.98 / 55.81 / 43.99 |
| **GLED-TransUNet** | 86.04 / 83.98 / 84.98 / 73.88 | 75.56 / 73.15 / 73.41 / 61.06 | 74.69 / 70.60 / 71.87 / 57.81 |

## 🧩Environment

The code is configured for Linux with the following environment:

| Component | Version |
| :--- | :--- |
| Python | 3.11 |
| PyTorch | 2.7.1+cu118 |
| CUDA runtime (PyTorch) | 11.8 |
| Training GPUs (paper) | 8 × NVIDIA GeForce RTX 4090 (24 GB each) |
| Evaluation GPU (paper) | 1 × NVIDIA GeForce RTX 4090 |

Create a Conda environment and install the dependencies from `requirements.txt`:

```bash
conda create -n gled python=3.11 -y
conda activate gled
pip install -r requirements.txt
```

## 📖Training

### Initialization weights

Download the R50+ViT-B/16 initialization weights using the provided script:

```bash
bash scripts/download_pretrained.sh
```

The expected path is `weights/R50+ViT-B_16.npz`, specified by `model.pretrained_npz` in `configs/512.yaml`. The script downloads the file and checks its SHA-256 checksum. These `.npz` weights initialize training; they are not the trained GLED-TransUNet `.pth` checkpoint.

### Training bash

Single-GPU training:

```bash
bash scripts/train.sh 0
```

Multi-GPU training with eight GPUs (DDP):

```bash
bash scripts/train.sh 0,1,2,3,4,5,6,7
```

## ✒️Evaluation

### Pretrained weights

The trained GLED-TransUNet checkpoint for 512 × 512 input resolution can be obtained from the following links:

| Download Source | Link | Access Code |
|:---:|:---:|:---:|
| Google Drive | [Download](https://drive.google.com/file/d/15jy87DGArFpx4kmS-6drewHnPXzjWO54/view?usp=sharing) | - |
| Baidu Netdisk | [Download](https://pan.baidu.com/s/1ClKFafeOxsn1Y-jXTSpglQ) | gled |

Place the downloaded checkpoint at `path/to/pretrained.pth`, or use another path and update the evaluation configuration accordingly. Use a full-model 512 × 512 checkpoint with all three proposed modules enabled.

### Toy Dataset

Due to the commercial nature of this project, the full XSPBS-2K dataset is currently not publicly available. However, we provide a small toy dataset for demonstration, recreational use, and preliminary evaluation of GLED-TransUNet.

| Download Source | Link | Access Code |
|:---:|:---:|:---:|
| Google Drive | [Coming Soon](YOUR_GOOGLE_DRIVE_URL) | - |
| Baidu Netdisk | [Coming Soon](YOUR_BAIDU_NETDISK_URL) | TBD |

Please note that the toy dataset is intended for demonstration purposes only and does not represent the complete XSPBS-2K benchmark.

### Configure evaluation

Update the following sections in `configs/512.yaml`.

To evaluate a model trained locally, retain the default checkpoint path `path/to/pretrained.pth` instead.

### Run evaluation

```bash
bash scripts/eval.sh 0
```

Or launch the evaluation directly:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluation.py --config configs/512.yaml --device cuda:0
```

## 🎨Visualization

### Inference and overlay rendering

To run inference on an image directory and save both indexed masks and RGB overlays:

```bash
bash scripts/predict_render.sh \
    --checkpoint weights/GLED-TransUNet-512.pth \
    --input-dir datasets/XSPBS-2K/test/images \
    --output-dir results \
    --device cuda:0
```

The outputs are:

```text
results/
├── masks/
└── overlays/
```

### Render existing prediction masks

Configure the input and output paths in `configs/512.yaml`:

```yaml
render:
  input_dir: work_dirs/gled_512/predictions
  output_dir: work_dirs/gled_512/rendered
```

Run:

```bash
bash scripts/render.sh
```

This converts indexed PNG predictions to color-coded RGB masks using the following palette:

| Category | RGB |
| :--- | :--- |
| Background | (0, 0, 0) |
| Trunk | (255, 0, 0) |
| Scaffold branch | (0, 255, 0) |
| First-order lateral branch | (255, 255, 0) |
| Second-order lateral branch | (128, 0, 128) |

## 🌍Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@article{WANG2026102832,
    title = {Learning to Segment Branches of Xanthoceras sorbifolium Trees for Spring Pruning},
    journal = {Smart Agricultural Technology},
    pages = {102832},
    year = {2026},
    issn = {2772-3755},
    doi = {https://doi.org/10.1016/j.atech.2026.102832},
    url = {https://www.sciencedirect.com/science/article/pii/S2772375526010555},
    author = {Yucheng Wang and Shiyu Mi and Fang Li and Tongxuan Fu and Jianjun He},
    keywords = {Smart agriculture, Plant phenotype, , Spring pruning, Branch segmentation}
}
```

## 💌Contact

For questions about the code, dataset, or model weights, please contact [wyc_24kbaekhyun@163.com](mailto:wyc_24kbaekhyun@163.com).
