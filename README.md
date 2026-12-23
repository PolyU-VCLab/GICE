<div align="center">

# GICE<br>Generalized Image Contrast Enhancement with Diffusion Priors

Ruodai Cui<sup>1</sup> · Shuaizheng Liu<sup>1,2</sup> · Rongyuan Wu<sup>1,2</sup> · Lei Zhang<sup>1,2,✉</sup>

<sup>1</sup> The Hong Kong Polytechnic University &nbsp; <sup>2</sup> OPPO Research Institute  
<sup>✉</sup> Corresponding author

[**arXiv**](https://arxiv.org/abs/2612.37444) · [**Model Weights**](https://huggingface.co/lahaina/GICE) · [**PyTorch Code**](src/) · [**MIT License**](LICENSE)

[Results](#results) · [Method](#method) · [Installation](#installation) · [Models](#models) · [Quick Start](#quick-start) · [Training](#training)

</div>

GICE enhances low-light, overexposed and backlit photos in **one denoising step**. A single model adjusts exposure while preserving detail in scenes affected by noise, blur or JPEG compression.

## Results

**Figure 1 · Backlit portrait.** Compare the buildings in the bright background (red) and the face in shadow (green). Each column shows the full scene, then the red and green regions at higher magnification.

| Input | Reti-Diff | Ex-Slot |
| :---: | :---: | :---: |
| ![Input](assets/panel-0.png) | ![Reti-Diff](assets/panel-1.png) | ![Ex-Slot](assets/panel-2.png) |
| **RAVE** | **UNICE** | **GICE (ours)** |
| ![RAVE](assets/panel-3.png) | ![UNICE](assets/panel-4.png) | ![GICE](assets/panel-5.png) |

All five methods were retrained under the same conditions. This scene has no ground-truth reference.

## Method

[![GICE architecture showing decomposition, adaptive fusion and one-step enhancement](assets/framework.jpg)](assets/framework.jpg)

**Figure 2 · GICE architecture.**

1. **Separate exposure from structure.** The decomposition network predicts an exposure-dependent component **E** from the input **I**. The residual **C = I − E** retains scene structure.
2. **Adapt the conditioning at each layer.** Two encoders extract features from **E** and **C**. Learned spatial weights control their contribution at each U-Net layer.
3. **Enhance in one step.** SD-Turbo refines the latent representation, and the VAE decoder uses skip connections to recover fine detail.

## Installation

We recommend **Python 3.11** and a CUDA-capable GPU. Install a PyTorch build compatible with your CUDA environment before installing the remaining dependencies if necessary.

```bash
git clone https://github.com/PolyU-VCLab/GICE.git
cd GICE
python -m pip install -r requirements.txt
```

Alternatively, use the provided Conda environment:

```bash
conda env create -f environment.yaml
conda activate gice
```

## Models

**Model weights:** [🤗 lahaina/GICE](https://huggingface.co/lahaina/GICE)

Download the **full-model checkpoint compatible with this repository** and place it at `checkpoints/gice.pkl` (or change the path below). You can browse the repository's files and download the appropriate checkpoint manually, or use the Hugging Face CLI:

```bash
pip install -U huggingface_hub
hf download lahaina/GICE --local-dir checkpoints/hf-gice
```

> **Checkpoint compatibility:** the inference code expects a PyTorch checkpoint with format `gice-adaptive-full-v2`, containing the full model state and backbone configurations. The Hugging Face repository may contain files with different names or formats; **verify compatibility** and set `--model_path` to the actual compatible `.pkl` file. Older LoRA-only or Retinex checkpoints cannot be loaded directly. A full checkpoint does not require a separate SD-Turbo download for inference.

## Quick Start

Place input images in a directory (e.g. `examples/input/`), then run:

```bash
python src/inference.py \
  --model_path checkpoints/gice.pkl \
  --input_dir examples/input \
  --output_dir results
```

Results are saved to `results/` with their original filenames. **Only one image per prediction is required**—no exposure metadata or paired input is needed.

To reduce memory use, optionally resize images to a fixed square resolution:

```bash
python src/inference.py \
  --model_path checkpoints/gice.pkl \
  --input_dir examples/input \
  --output_dir results_512 \
  --size 512
```

By default, inference preserves the original image dimensions, padding to multiples of 8 internally and cropping back after processing. `--size 512` instead resizes the output to 512 × 512.

## Training

### Data layout

The training script expects aligned multi-exposure sequences and corresponding pseudo-ground-truth images. For example:

```text
data/
├── MES/
│   └── fivek/
│       ├── -3/0001.png
│       ├── -2/0001.png
│       ├── -1/0001.png
│       ├──  0/0001.png
│       ├── +1/0001.png
│       ├── +2/0001.png
│       └── +3/0001.png
└── pseudoGT/
    └── fivek/
        └── 0001.png
```

Images of the same scene must share a filename, dimensions, and spatial alignment. At least two distinct exposure levels are required. The data loader samples two exposures and applies synchronized spatial transformations. The repository **does not include** the raw multi-exposure datasets or the full upstream pseudo-GT generation pipeline.

### Smoke test

```bash
python src/train_pix2pix_turbo.py \
  --input_folder data/MES \
  --gt_folder data/pseudoGT \
  --output_dir output/smoke \
  --train_batch_size 1 \
  --learning_rate 1e-5 \
  --max_train_steps 2 \
  --lr_warmup_steps 0 \
  --checkpointing_steps 2
```

### Multi-GPU training example

```bash
accelerate launch --multi_gpu --num_processes 8 src/train_pix2pix_turbo.py \
  --input_folder data/MES \
  --gt_folder data/pseudoGT \
  --output_dir output/gice-full \
  --train_batch_size 2 \
  --mixed_precision bf16 \
  --learning_rate 1e-5 \
  --adam_weight_decay 0.01 \
  --lr_scheduler cosine \
  --lr_warmup_steps 10000 \
  --max_train_steps 500000 \
  --checkpointing_steps 500 \
  --dataloader_num_workers 2 \
  --gradient_checkpointing
```

Checkpoints are saved to `output/gice-full/checkpoints/latest.pkl`. Training initializes its backbone from [`stabilityai/sd-turbo`](https://huggingface.co/stabilityai/sd-turbo) unless `--pretrained_model_name_or_path` specifies another local Diffusers-format backbone. Use `--no_degradation` if the input MES images have already been degraded to avoid double augmentation.

## Repository Structure

```text
GICE/
├── assets/                       # Figures used in this README
├── src/
│   ├── inference.py              # Single-image inference CLI
│   ├── train_pix2pix_turbo.py    # Training entry point
│   ├── pix2pix_turbo.py          # GICE model and checkpoint I/O
│   ├── adaptive_composition.py   # Decomposition and adaptive fusion
│   ├── model.py                  # SD-Turbo backbone and VAE skips
│   └── my_utils/                # Data loading, losses, degradation
├── requirements.txt
├── environment.yaml
└── LICENSE
```

## License

This repository is distributed under the terms of the [MIT License](LICENSE). Model weights and third-party datasets may have separate license terms; consult their respective sources.
