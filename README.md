# EffGS: Efficient and High-Fidelity Gaussian Splatting

<p align="center">
  <a href="https://arxiv.org/abs/2609.39553"><strong>Paper</strong></a> |
  <a href="https://cypressli01.github.io/EffGS/"><strong>Project Page</strong></a>
</p>

<p align="center">
  <img src="assets/top.png" width="100%">
</p>


## Overview

**EffGS** is an efficient and high-fidelity Gaussian Splatting framework designed
for both bounded and large-scale scene reconstruction.

EffGS improves the quality-efficiency trade-off of 3D Gaussian Splatting through the following components.

- **Frequency-Aware Optimization**, which combines reconstruction errors with
  stage-dependent Difference-of-Gaussians guidance for primitive allocation and
  reconstruction supervision.
- **Localized Densification and Pruning (LDP)**, which restricts density control
  to Gaussians with valid projected footprints in the sampled views.
- **Adaptive Primitive Compactness**, which introduces learnable per-Gaussian
  scale modulation to adapt effective primitive support while retaining efficient
  Compact Box rasterization.

<p align="center">
  <img src="assets/pipeline.png" width="100%">
</p>

## Highlights

- 🚀 Efficient training across both bounded and city-scale scenes.
- 🎯 High-fidelity novel-view synthesis with improved reconstruction quality.
- 🌆 Scalable to large and complex urban scenes.
- 🔍 Frequency-aware guidance for detail-preserving Gaussian allocation.
- 📍 View-localized densification and pruning.
- 📦 Learnable primitive compactness for improved quality-efficiency trade-offs.

## News

- **[2026-12-23]** We released the EffGS code.
- **[2026-12]** Our paper was accepted at **ICLR 2027**.
- **[2026-10-01]** We released the [paper on arXiv](https://arxiv.org/abs/2609.39553).

## Updated Mill-19 results

We optimized parts of the EffGS training code and introduced automatic stopping.
On both Mill-19 scenes, the updated implementation achieved higher PSNR and SSIM
and lower LPIPS than the single-GPU EffGS results in our [paper](https://arxiv.org/abs/2609.39553).

| Scene | EffGS | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Building | Paper | 22.05 | 0.728 | 0.276 |
| Building | Updated (Auto) | **22.09** | **0.767** | **0.271** |
| Rubble | Paper | 25.31 | 0.783 | 0.282 |
| Rubble | Updated (Auto) | **25.79** | **0.795** | **0.267** |

Both updated runs used a single RTX 4090 and stopped at 46,000 steps.
We report mean scores over all held-out views at 1152 × 864 resolution
(20 for Building and 21 for Rubble).

## Installation

Use Linux with an NVIDIA GPU and a compatible CUDA toolkit.

```bash
git clone https://github.com/CypressLi01/EffGS.git
cd EffGS
conda env create -f environment.yml
conda activate effgs
bash scripts/install_extensions.sh
```

## Dataset organization

```text
data/
├── mipnerf360/      # bicycle, garden, room, ...
├── db/              # playroom, drjohnson
├── tanksandtemples/ # truck, train
├── mill19/          # Building, Rubble
└── urban_scene_3d/  # Residence, Sci-Art
```

See the [Mip-NeRF 360 project page](https://jonbarron.info/mipnerf360/) and the [3DGS data instructions for Tanks & Temples and Deep Blending](https://github.com/graphdeco-inria/gaussian-splatting#running).

For **Building** and **Rubble**, download [Mill-19](https://github.com/cmusatyalab/mega-nerf#mill-19). For **Residence** and **Sci-Art**, use the [UrbanScene3D V1 photos](https://github.com/Linxius/UrbanScene3D#urbanscene3d-v1) and [Mega-NeRF camera poses](https://github.com/cmusatyalab/mega-nerf#urban-scene-3d).

Follow [CityGaussian](https://github.com/Linketic/CityGaussian/blob/main/doc/data_preparation.md#prepare-mill19--urbanscene3d-datasets) to prepare all four scenes with the [precomputed COLMAP results](https://github.com/Linketic/CityGaussian/blob/main/doc/data_preparation.md#download-colmap-results). Use the scene names above, link `val` as `test`, and link each split’s `rgbs` as `images` if needed. Both `train/` and `test/` should contain `images/` and `sparse/0/`.

## Training and evaluation

For scene-specific settings, refer to the [FastGS-Base](https://github.com/fastgs/FastGS/blob/main/train_base.sh) and [FastGS-Big](https://github.com/fastgs/FastGS/blob/main/train_big.sh) training scripts.

To help ensure convergence, EffGS uses **Auto** by default to stop training once PSNR stabilizes on the training views.

### EffGS-Base

```bash
bash scripts/scene.sh data/mipnerf360/room --evaluate
bash scripts/scene.sh data/mipnerf360/room 30000 --evaluate
```

### EffGS-Big

```bash
bash scripts/scene.sh data/mipnerf360/garden --preset big --evaluate
```

### City-scale scenes

```bash
bash scripts/building.sh data/mill19/Building --evaluate
bash scripts/rubble.sh data/mill19/Rubble --evaluate
bash scripts/scene.sh data/urban_scene_3d/Residence --preset city --evaluate
bash scripts/scene.sh data/urban_scene_3d/Sci-Art --preset city --evaluate
```

<details>
<summary>EffGS hyperparameters</summary>

Pass each option with a leading `--`.

| Option | Default | Role and tuning |
|---|---:|---|
| effgs_lambda_freq | 0.1 | Weight of the masked L1 loss. Ordinary L1 receives 1 minus this weight and lambda_dssim. Set to zero to disable masked supervision only. |
| effgs_freq_scale | 0.2 | Linear image scale for the loss mask. Increase for finer structures at higher filtering cost. |
| effgs_schedule_steps | 30000 | Frequency schedule horizon. The terminal value is held during extended training. |
| effgs_threshold_start / effgs_threshold_end | 1 / 1 | Linear densification score cutoffs. Raise the end value to limit late growth. |
| effgs_gamma_strength | 0.1 | Slope in the per-Gaussian scale multiplier `2 sigmoid(strength × beta)`. Higher values make the scale more sensitive to beta. |
| effgs_beta_lr | 0.001 | Modulation learning rate. Reduce it if scale updates fluctuate. |
| effgs_reset_interval | 1000 | Steps between beta resets during densification. Zero disables resets. |
| effgs_min_gamma | 0.01 | Low-modulation cutoff for pruning candidates during densification. Increasing it admits more candidates. |

</details>

## Acknowledgments

We thank the authors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [FastGS](https://github.com/fastgs/FastGS) for their work and open-source code, which helped us develop EffGS.

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{li2026effgs,
  title   = {{EffGS}: Efficient and High-Fidelity Gaussian Splatting},
  author  = {Li, Changbai and Yang, Shuo and Yang, Yichen and Shao, Shuwei and Tan, Huobin},
  journal = {arXiv preprint arXiv:2609.39553},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.39553}
}
```
