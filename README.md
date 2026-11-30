<div align="center">

# BiSF-Net

### Bidirectional Spatial-Frequency Extraction and Fusion Network for Underwater Image Enhancement

[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Status-Under%20Review-orange.svg)](#)

</div>

> **Note:** This work is currently under review at *Ocean Engineering*. The code is released for reproducibility and will be updated upon acceptance.

## News

- **2026-11-30**: Training / testing code and pretrained-model instructions released.
- **2026-11**: Paper submitted to *Ocean Engineering* (first-round revision completed).

## Overview

BiSF-Net enhances underwater images by bidirectionally extracting and fusing spatial and frequency cues: a high-frequency branch restores details and edges, a low-frequency branch corrects color and illumination, and a spatial-frequency interaction module couples the two domains at every stage. Depthwise separable convolutions keep the model lightweight, and a stage-coupled supervision strategy (pixel + structural + perceptual losses) stabilizes training.

<p align="center">
    <img src="image/Overall framework.png" width="70%">
</p>

<p align="center">
    <img src="image/Core idea.png" width="45%">
</p>

**Highlights**

- Bidirectional spatial-frequency extraction and fusion with cross-domain interaction at multiple scales.
- Lightweight design: depthwise separable convolutions, half-instance normalization and gated feed-forward blocks.
- Stage-coupled supervision combining SmoothL1 pixel, SSIM structural and VGG19 perceptual losses.
- Strong accuracy / efficiency trade-off on UIEB and LSUI, validated in real water-tank experiments.

## Quantitative Results

Full-reference results reported in the paper (best in **bold** among compared methods):

| Dataset | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:-------:|:-----------:|:------:|:-------:|
| UIEB    | **22.9702** | **0.9013** | **0.0760** |
| LSUI    | **25.1540** | **0.8748** | **0.1475** |

| FLOPs (G) ↓ | Params (M) ↓ | Runtime (s) ↓ |
|:-----------:|:------------:|:-------------:|
| 19.80       | 11.85        | 0.1777        |

Runtime is measured at 256×256 with batch size 8 under an identical protocol for all methods.

<p align="center">
    <img src="image/Performance comparison.jpeg" width="70%">
</p>

## Repository Structure

```text
.
├── BiSF_UIE_arch.py          # BiSF-Net architecture
├── BiSF_model.py             # training / validation wrapper (losses, optimizer, checkpoints)
├── train.py                  # training entry
├── test_non0.py              # enhancement entry (saves enhanced images)
├── test_PSNR.py              # full-reference evaluation (PSNR / SSIM / LPIPS)
├── networks.py               # VGG19 feature extractor for the perceptual loss
├── pytorch_ssim.py           # SSIM loss
├── arch_util.py              # layer / weight-init utilities
├── utils.py                  # logging, plotting and metric helpers
├── train_data_aug_local.py   # training dataset with augmentation
├── val_data_train.py         # validation dataset during training
├── val_data.py               # test / evaluation datasets
├── extract_name.py           # generates data_list.txt
├── requirements.txt
├── image/                    # figures used in this README
├── data/                     # datasets (not tracked)
└── ckpt/                     # checkpoints (not tracked)
```

## Getting Started

### Requirements

```bash
pip install -r requirements.txt
```

Main versions: Python 3.8, torch 2.4.1, torchvision 0.19.1 (CUDA 12.1), opencv-python, basicsr, lpips, mmcv, mmengine.

### Pretrained VGG19 weights

Training uses a pretrained VGG19 to compute the perceptual loss. Download the official torchvision weights and place them at `./pretrained/vgg19.pth`:

```bash
mkdir -p pretrained
wget https://download.pytorch.org/models/vgg19-dcbb9e9d.pth -O pretrained/vgg19.pth
```

### Dataset

Organize your dataset as follows. Images in `input/` and `gt/` must share the same file names, and `data_list.txt` lists the file names in `input/` (one per line).

```text
data/
└── uieb/
    ├── train/
    │   ├── input/          # degraded images
    │   ├── gt/             # ground-truth images
    │   └── data_list.txt
    ├── valid/
    │   ├── input/
    │   ├── gt/
    │   └── data_list.txt
    └── test/
        ├── *.png / *.jpg   # images to be enhanced (placed directly in this folder)
        ├── data_list.txt
        ├── input/          # optional: degraded images for full-reference evaluation
        └── gt/             # optional: ground truth for full-reference evaluation
```

You can generate `data_list.txt` by editing the paths in `extract_name.py` and running:

```bash
python extract_name.py
```

### Train

```bash
python train.py -d UIEB -t ./data/uieb/train/ -v ./data/uieb/valid/ \
    -b 32 -e 500 -lr 0.0001 --ckpt-save-path ./ckpts --cuda
```

> Notes: `-t` / `-v` must end with a `/` (the code concatenates `data_list.txt` directly). Checkpoints are saved under `./ckpts/<dataset>-<time>/`. Drop `--cuda` to train on CPU. Defaults follow the paper: batch size 32, 500 epochs, Adam (lr 1e-4, betas 0.9 / 0.99) with cosine-annealing warm restarts (T0 = 50, Tmult = 50); inputs are resized to 256×256.

### Enhance test images

Pass the folder that directly contains your test images and `data_list.txt` via `-t`, then run:

```bash
python test_non0.py -t ./data/uieb/test/ \
    -c ./ckpts/xxx/BiSF-Net-epochXXX-psnrXX-ssimX-lpipsX.pt \
    -o ./results
```

By default, all test images are resized to 256×256 (override with `-target_size W H`, both divisible by 8) and processed with batch size 8. Enhanced images are saved as PNG files in the output directory.

### Evaluate (PSNR / SSIM / LPIPS)

With `input/` and `gt/` present under the test folder:

```bash
python test_PSNR.py -d UIEB -c ./ckpts/xxx/BiSF-Net-epochXXX-psnrXX-ssimX-lpipsX.pt
```

Supported datasets: `UIEB`, `LSUI`, `UFO` (and a custom folder via `-t`). Images are resized to 256×256 for metric computation.

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{yin2026bisfnet,
  title   = {BiSF-Net: Bidirectional Spatial-Frequency Extraction and Fusion Network for Underwater Image Enhancement},
  author  = {Yin, Xuefeng and others},
  journal = {Ocean Engineering (under review)},
  year    = {2026}
}
```

## Acknowledgement

This code is based on [BasicSR](https://github.com/XPixelGroup/BasicSR), [UHDFour](https://github.com/Li-Chongyi/UHDFour) and [Restormer](https://github.com/swz30/Restormer). Thanks for their awesome work.

## License

This project is released under the [MIT License](LICENSE).

## Contact

For any inquiries or questions, don't hesitate to get in touch by email: 18012827344@163.com