<div align="center">

# VGTT: Feed-Forward Visual Geometry Token Transmission<br>for 6G Immersive Communication

[![arXiv](https://img.shields.io/badge/arXiv-2612.xxxxx-b31b1b.svg)](https://arxiv.org/abs/2612.xxxxx)
[![IEEE](https://img.shields.io/badge/IEEE-JSAC-blue.svg)](https://ieeexplore.ieee.org/document/11839524)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://qin-jingyun.github.io/VGTT)
[![License](https://img.shields.io/badge/License-MIT-yellowgreen.svg)](LICENSE)
[![Email](https://img.shields.io/badge/Contact-Email-orange.svg)](mailto:hailong.qin@bupt.edu.cn)

[Hai-Long Qin](https://scholar.google.com/citations?user=N33wbdEAAAAJ)¹, [Jincheng Dai](https://scholar.google.com/citations?user=0I_YtFsAAAAJ)¹, [Sixian Wang](https://scholar.google.com/citations?user=f9s8H6UAAAAJ)², [Guo Lu](https://scholar.google.com/citations?user=R9iwlJcAAAAJ)², [Lei Luo](https://scholar.google.com/citations?user=jvrxePoAAAAJ)³,  
[Ce Zhu](https://scholar.google.com/citations?user=C7iZbYMAAAAJ)⁴, [Wenjun Zhang](https://ieeexplore.ieee.org/author/37278428800)², [Ping Zhang](https://ieeexplore.ieee.org/author/37274503400)¹

¹ Beijing University of Posts and Telecommunications (BUPT)  
² Shanghai Jiao Tong University (SJTU)  
³ Chongqing University of Posts and Telecommunications (CQUPT)  
⁴ University of Electronic Science and Technology of China (UESTC)

</div>

<div align="justify">

## ⚡ TL;DR

We propose **VGTT**, a wireless 3D delivery paradigm for 6G immersive communication. Instead of sending raw 3D primitives or compressed 2D views, VGTT transmits geometry-aware semantic tokens distilled by cross-view spatial reasoning.

- **Unified Token Representation**
  Tokens distilled at the transmitter serve multiple 3D attributes, so the receiver predicts depth maps, point clouds, and camera poses in a single feed-forward pass.
- **Channel-Aware JSCC Design**
  Three components, LARA, DLCM, and CLIS, built on a neural joint source-channel codec, handle bandwidth allocation, channel protection, and feature recovery end to end.
- **Dual-Level Transmission**
  Geometric semantics and spatial detail are sent as two complementary levels, carried by a deep token anchor and a shallow token anchor.

In short, VGTT trades off bandwidth, latency, and fidelity while keeping channel robustness and task versatility, as a foundation for closed-loop digital twin networks.

</div>

<p align="center">
  <img src="./images/pipeline.png" alt="VGTT Pipeline" style="width:100%">
</p>

<div align="justify">

## 📖 Abstract

Synchronizing the 3D physical world with its digital counterpart is a core real-to-sim task of digital twin networks (DTNs) for 6G immersive communication. To build such a twin, the receiver needs several geometric attributes that downstream 3D tasks use together. Existing methods separate the representation and the transmission of these attributes: the occupancy-unit paradigm sends raw 3D primitives in one fixed format such as point clouds, while the pixel-feature paradigm sends compressed 2D views without conveying geometry and leaves the receiver to recover it. **We propose Visual Geometry Token Transmission (VGTT), a paradigm that transmits geometry-aware semantic tokens as a unified representation**, distilled through cross-view spatial reasoning at the transmitter, and predicts multiple 3D attributes from these tokens at the receiver in a single feed-forward pass. Under bandwidth and channel constraints, VGTT treats geometric semantics and spatial detail as two complementary levels and integrates three channel-aware components, LARA, DLCM, and CLIS, built on neural joint source-channel coding, to handle bandwidth allocation, channel protection, and feature recovery end to end. Experiments show that VGTT holds a bandwidth, latency, and fidelity trade-off while keeping channel robustness and task versatility, **offering a scalable foundation for closed-loop DTNs in 6G immersive communication.**

## 🧩 Codebase Overview

We release the core VGTT modules and the two-stage training implementation, together with instructions for training VGTT on CO3Dv2. For evaluation and benchmarking on other datasets, please follow the corresponding [official protocols](https://github.com/facebookresearch/vggt/blob/4b8be14b574b58c91ecd699122daf3d8004901d4/evaluation/README.md#camera-pose-estimation-on-co3d).

We do not currently plan to release pretrained VGTT checkpoints and are working toward bringing VGTT to edge devices. For questions, please contact [hailong.qin@bupt.edu.cn](mailto:hailong.qin@bupt.edu.cn).

The repository is organized as follows:

```text
VGTT/
├── assets/
│   └── ...
├── images/
│   └── ...
├── third_party/
│   └── VGGT-LICENSE.txt
├── vgtt/
│   ├── __init__.py
│   ├── model.py
│   ├── codec.py
│   ├── channel.py
│   ├── data.py
│   └── losses.py
├── index.html
├── train.py
├── requirements.txt
├── LICENSE
└── README.md
```

| File | Description |
| :--- | :--- |
| [`train.py`](train.py) | Entry point for both training stages, optimization, distributed training, and checkpoint management |
| [`vgtt/model.py`](vgtt/model.py) | VGGT integration, feature extraction, stage-specific parameter freezing, and geometry prediction |
| [`vgtt/codec.py`](vgtt/codec.py) | LARA, dual JSCC encoders, DLCM/DLCD, shared decoder, and CLIS |
| [`vgtt/channel.py`](vgtt/channel.py) | I/Q processing, power normalization, and wireless channel models |
| [`vgtt/data.py`](vgtt/data.py) | CO3Dv2 sequence loading, calibration-aware transforms, scene normalization, and distributed sampling |
| [`vgtt/losses.py`](vgtt/losses.py) | Losses for recovered anchors, inferred auxiliary features, and predicted geometry |

## 🔄 Training Pipeline

VGTT is trained in two stages, as illustrated below. Stage I performs channel-aware self-distillation to train the communication modules while keeping the pretrained VGGT backbone and geometry heads frozen. Stage II performs end-to-end geometry-forcing by jointly optimizing the communication modules, the deep backbone blocks, and the geometry heads.

<p align="center">
  <img src="./images/training.png" alt="VGTT two-stage training strategy" width="75%">
</p>

| Stage | Trainable components | Epochs | Peak learning rate |
| :--- | :--- | :--- | :--- |
| I: Channel-Aware Self-Distillation | VGTT communication modules | 200 | `1e-4` |
| II: End-to-End Geometry-Forcing | Communication modules, AA frame/global blocks 18–23, and all three geometry heads | 100 | `1e-5` |

Stage II starts from the best Stage I checkpoint and uses a fresh optimizer and learning-rate schedule.

## ⚙️ Environment Setup

The recommended environment is:

- **OS:** Ubuntu 22.04 LTS
- **Python:** 3.10–3.12
- **PyTorch:** 2.7.1
- **torchvision:** 0.22.1
- **CUDA:** 12.6

Create and activate a virtual environment, then install the dependencies. The example uses the CUDA 12.6 PyTorch wheels; select the wheel index matching your system from the [official PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v271).

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install huggingface_hub requests tqdm

python train.py --help
```

The VGGT dependency is pinned to commit `a288dd0f14786c93483e45524328726ab7b1b4ce` to ensure compatibility with the released implementation, rather than automatically installing the latest upstream version. If you need a different PyTorch build, select the matching wheels from the [official PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v271).

## 📦 Prepare Data

The released training implementation uses CO3Dv2 RGB-D sequences, the corresponding VGGT camera annotations, and the public VGGT-1B backbone weights. Set the paths below once in your shell. If you already have these assets, point the variables to their existing locations and skip the corresponding downloads.

```bash
export VGTT_ASSETS="$HOME/datasets/vgtt"
export CO3D_ROOT="$VGTT_ASSETS/co3dv2"
export CO3D_ANNOTATIONS="$VGTT_ASSETS/co3d_anno"
export VGGT_WEIGHTS="$VGTT_ASSETS/VGGT-1B/model.safetensors"

mkdir -p "$CO3D_ROOT" "$CO3D_ANNOTATIONS" "$(dirname "$VGGT_WEIGHTS")"
```

**Download RGB-D sequences.** One complete training category is sufficient to follow the instructions below. This example uses `baseballglove` and the [official CO3Dv2 downloader](https://github.com/facebookresearch/co3d#automatic-batch-download).

```bash
git clone https://github.com/facebookresearch/co3d.git "$VGTT_ASSETS/co3d-tools"
git -C "$VGTT_ASSETS/co3d-tools" checkout --quiet eb51d7583c56ff23dc918d9deafee50f4d8178c3

python "$VGTT_ASSETS/co3d-tools/co3d/download_dataset.py" \
  --download_folder "$CO3D_ROOT" \
  --download_categories baseballglove \
  --checksum_check
```

To use additional categories, provide a comma-separated list to `--download_categories` and download the matching annotation files below.

**Download camera annotations and backbone weights.** The loader reads the per-category `*_train.jgz` files from the [VGGT CO3D annotation release](https://huggingface.co/datasets/JianyuanWang/co3d_anno/tree/ac73791e69653cedbf93af95347e558052111de1). Each annotation record associates an image path with its camera intrinsics and world-to-camera extrinsics. The [VGGT-1B checkpoint](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) initializes the geometry backbone and prediction heads.

```bash
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

for category in ["baseballglove"]:
    hf_hub_download(
        repo_id="JianyuanWang/co3d_anno",
        repo_type="dataset",
        filename=f"{category}_train.jgz",
        revision="ac73791e69653cedbf93af95347e558052111de1",
        local_dir=os.environ["CO3D_ANNOTATIONS"],
    )

hf_hub_download(
    repo_id="facebook/VGGT-1B",
    filename="model.safetensors",
    revision="860abec7937da0a4c03c41d3c269c366e82abdf9",
    local_dir=Path(os.environ["VGGT_WEIGHTS"]).parent,
)
PY
```

Add every downloaded training category to the Python list. Keep the original CO3Dv2 filenames and directory layout. For a scene in `baseballglove`, the loader expects:

```text
$CO3D_ROOT/
└── baseballglove/
    └── <sequence>/
        ├── images/
        │   └── frame000001.jpg
        ├── depths/
        │   └── frame000001.jpg.geometric.png
        └── depth_masks/
            └── frame000001.png

$CO3D_ANNOTATIONS/
└── baseballglove_train.jgz
```

**Verify a training sample.** Run this check before starting training. It loads RGB, depth, validity masks, and camera calibration through the repository's training dataset.

```bash
python - <<'PY'
import os
from vgtt.data import CO3DDataset

dataset = CO3DDataset(os.environ["CO3D_ROOT"], os.environ["CO3D_ANNOTATIONS"])
sample = dataset[0, 4, 0]  # Sequence index, number of views, sampling seed.

print("Eligible sequences:", len(dataset))
print("Image shape:", tuple(sample["images"].shape))
print("Valid depth pixels:", sample["point_masks"].sum().item())
PY
```

With the default crop size, the image shape should be `(4, 3, 518, 518)`. The number of eligible sequences depends on the downloaded categories and available data. The loader uses sequences with at least 24 annotated frames and samples 4–16 views per scene by default.

## 🏋️ Train VGTT

Run the two stages in order from the repository root. Both stages write their checkpoints to `runs/vgtt/` in the commands below.

### Stage I: Channel-Aware Self-Distillation

Stage I initializes from the public VGGT-1B weights and trains the communication modules while the inherited VGGT backbone and geometry heads remain frozen.

```bash
python train.py --stage 1 \
  --data-root "$CO3D_ROOT" \
  --annotation-root "$CO3D_ANNOTATIONS" \
  --vggt-checkpoint "$VGGT_WEIGHTS" \
  --output-dir runs/vgtt
```

### Stage II: End-to-End Geometry-Forcing

Stage II loads the best Stage I checkpoint, unfreezes AA blocks 18–23 and the three geometry heads, and jointly optimizes them with the communication modules.

```bash
python train.py --stage 2 \
  --data-root "$CO3D_ROOT" \
  --annotation-root "$CO3D_ANNOTATIONS" \
  --stage1-checkpoint runs/vgtt/stage1_best.pt \
  --output-dir runs/vgtt
```

**Distributed training.** The trainer supports one process per GPU with `torchrun`. Set `NPROC_PER_NODE` to the number of GPUs and replace `python train.py` in either command above with `torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" train.py`.

**Training Configuration.** The following table summarizes the main defaults. Run `python train.py --help` for the complete list of command-line options.

| Setting | Default | Command-line option |
| :--- | :--- | :--- |
| Channel | AWGN | `--channel awgn` or `--channel rayleigh` |
| Training SNR | 1, 4, 7, 10, 13 dB | `--snr-db` |
| Patch CBR | Budgets corresponding to 64, 128, 256, and 512 real symbols per token | `--cbr` |
| Views per scene | 4–16 | `--min-views`, `--max-views` |
| Image size | 518 × 518 | `--image-size` |
| Scenes per device per microbatch | 1 | `--batch-size` |
| Gradient accumulation | 4 steps | `--accumulation-steps` |
| Data loader workers | 2 | `--num-workers` |
| Precision | BF16 when supported on CUDA; otherwise FP16 on CUDA and FP32 on CPU | `--precision fp32`, `--precision bf16`, or `--precision fp16` |

The default image size is divisible by the VGGT patch size of 14. If GPU memory is limited, reduce the view count (for example, use `--max-views 4`) and, if necessary, choose a smaller `--image-size` that is divisible by 14. Use `--num-workers 0` for serial data loading.

**Channel and rate settings.** The default channel is AWGN; `--channel rayleigh` selects phase-compensated Rayleigh fading. The training loop samples the SNR and target CBR from the configured lists. The `--cbr` argument specifies the patch CBR $\rho$ in complex channel uses per RGB source value. With patch width $p=14$, the shared budget is

$$
D_\rho = \mathrm{round}(6p^2\rho)
       = \mathrm{round}(1176\rho)
$$

real symbols per token. For example, `--cbr 0.05442177 0.10884354` selects budgets of 64 and 128 real symbols. Camera and register tokens use the same per-token budget as patch tokens. The codec reports both patch CBR and actual CBR, including special-token overhead and final I/Q padding.

During training, half of the updates sample a uniform random allocation split and use hard prefix masks; the other half use LARA to predict the split and apply a differentiable transmit ramp. Stage II inherits the Stage I channel, SNR list, CBR list, image size, and view range unless explicitly overridden.

**Optimization and supervision.** Both stages use AdamW with weight decay `0.05`, gradient clipping at `1.0`, and cosine learning-rate decay following `1,000` optimizer updates of linear warmup. The peak learning rates are `1e-4` for Stage I and `1e-5` for Stage II. The weights $(\lambda_1, \lambda_2, \lambda_3)$ in Eq. (4) are $(1, 0.5, 0.1)$ in Stage I and $(0.1, 0.1, 1)$ in Stage II. Camera supervision uses an $L_1$ loss, while depth and point-map supervision use masked BerHu losses on valid values.

**Checkpoints and resume.** At each completed epoch, the trainer saves the following files in the output directory:

| File | Contents |
| :--- | :--- |
| `stage1_best.pt` / `stage2_best.pt` | Model weights from the epoch with the lowest globally averaged **training** objective |
| `stage1_last.pt` / `stage2_last.pt` | Latest model, optimizer and scaler states, completed epoch, and update counter |

The best checkpoints are selected using the training objective, not a validation metric. Keep the best and last files together. To resume an interrupted stage, use its `*_last.pt` checkpoint. Resume at an epoch boundary with the same dataset and process count; the checkpoint restores the saved training configuration. For example, to resume Stage II:

```bash
python train.py --stage 2 \
  --data-root "$CO3D_ROOT" \
  --annotation-root "$CO3D_ANNOTATIONS" \
  --resume runs/vgtt/stage2_last.pt
```

For Stage I, use `--stage 1` and `runs/vgtt/stage1_last.pt` in the same way.

## 🙏 Acknowledgement

We implement VGTT primarily based on [VGGT](https://github.com/facebookresearch/vggt), with some components drawing on [SwinJSCC](https://github.com/semcomm/SwinJSCC). We sincerely thank the authors and contributors of both projects for their valuable work. We also gratefully acknowledge everyone who contributed to the preparation of the training data.

## 📝 Citation

If you find this work helpful, please consider citing:

```bibtex
@article{qin-vgtt,
    title   = {VGTT: Feed-Forward Visual Geometry Token Transmission for 6G Immersive Communication},
    author  = {Qin, Hai-Long and Dai, Jincheng and Wang, Sixian and Lu, Guo and Luo, Lei and Zhu, Ce and Zhang, Wenjun and Zhang, Ping},
    journal = {IEEE Journal on Selected Areas in Communications},
    year    = {2026}
}
```

</div>
