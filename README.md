# EffGS: Efficient and High-Fidelity Gaussian Splatting

<p align="center">
  <a href="https://arxiv.org/abs/2609.39553"><strong>Paper</strong></a> |
  <a href="https://github.com/CypressLi01/EffGS"><strong>Project Page</strong></a>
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

## Code

This single-GPU implementation includes training, PLY export, held-out evaluation and CUDA extension sources.

## Installation

Use Linux, an NVIDIA GPU, a compatible driver and C++ compiler, and a CUDA toolkit with NVCC. The environment file targets the historical Python 3.7 / PyTorch 1.12.1 / CUDA 11.6 runtime. The build example uses CUDA Toolkit 11.8. Adjust the toolkit path to your installation.

```bash
conda env create -f environment.yml
conda activate effgs
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
bash scripts/install_extensions.sh
python -m unittest discover -s tests -v
```

For PyTorch 1.12 on an RTX 4090, leave `TORCH_CUDA_ARCH_LIST` unset for automatic detection or set it to `8.6+PTX`.

The installer builds simple-knn, fused-ssim and `diff_gaussian_rasterization_effgs` from the bundled sources. Rebuild after changing the CUDA sources. The CUDA test checks masked counting, rendering and backpropagation. It is skipped on CPU-only hosts.

## Data

Use undistorted COLMAP PINHOLE or SIMPLE_PINHOLE cameras. Supply images, camera records and a training point cloud. COLMAP binary and text records are supported. The loader prefers points3D.ply, then points3D.bin, then points3D.txt.

```text
garden/
  images_4/
  sparse/0/{cameras.bin,images.bin,points3D.bin}

Building/
  train/images/
  train/sparse/0/{cameras.bin,images.bin,points3D.bin}
  test/images/
  test/sparse/0/{cameras.bin,images.bin}
```

A single COLMAP reconstruction holds out sorted image indices 0, 8, 16, ... for testing. Native train/test directories use the supplied splits. At least three training views with distinct camera centers are required.

| Scenes | Default image policy |
|---|---|
| bicycle, flowers, garden, stump, treehill | Prefer images_4, otherwise downsample images by 4 per axis |
| room, counter, kitchen, bonsai | Prefer images_2, otherwise downsample images by 2 per axis |
| truck, train, playroom, drjohnson | Use images with width capped at 1600 pixels |
| building, rubble | Use native splits and images. Resize 4608 × 3456 inputs to 1152 × 864 and keep other sizes |

Use `-i images -r 4` for original images with explicit 4× downsampling, or `-i images_4 -r 1` for pre-resized inputs. The factor applies to the selected folder. The city preset keeps RGB data in host memory.

## Scene presets

The [scene preset](presets.py) key defaults to the directory name in lowercase. Pass `--scene garden` when using a renamed directory. Unknown keys use the common settings for the selected preset. Explicit options override the preset. Inspect the resolved configuration without importing CUDA extensions.

```bash
python train.py -s /data/garden --preset big --iterations 30000 --dry-run
python train.py -s /data/flowers --dry-run
```

| FastGS option | EffGS option | Role |
|---|---|---|
| lowfeature_lr | effgs_dc_lr | DC color learning rate |
| highfeature_lr | effgs_sh_lr | Higher-order SH learning-rate parameter, divided by 20 in Adam |
| loss_thresh | effgs_error_threshold | Normalized pixel-error threshold |
| grad_thresh | effgs_clone_grad | Cloning gradient gate |
| grad_abs_thresh | effgs_split_grad | Splitting absolute-gradient gate |
| dense | effgs_split_ratio | Base-scale boundary relative to scene extent |
| mult | effgs_box_factor | Compact Box multiplier |

## Training and evaluation

Run from the repository root. Use a separate empty output directory for each run.

```bash
bash scripts/scene.sh /data/garden 30000 --preset base --evaluate
bash scripts/scene.sh /data/bicycle 30000 --preset big --evaluate
bash scripts/scene.sh /data/room 35000 --evaluate
bash scripts/scene.sh /data/flowers auto --effgs_max_iter 60000 --evaluate
bash scripts/building.sh /data/Mill19/Building auto --evaluate
bash scripts/rubble.sh /data/Mill19/Rubble 30000 -m output/rubble30 --evaluate
python evaluate.py -m output/rubble30 --iteration 30000 --save-images
```

Omitting the iteration argument selects auto. The output directory defaults to `output/<scene>_<preset>_<iterations>`. Training writes `config.json`, `stop.json` and `point_cloud/iteration_<step>/point_cloud.ply`. Auto also writes `monitor.json` and `trace.jsonl`. PLY exports are for rendering and do not contain optimizer state.

Evaluation computes PSNR, SSIM and LPIPS on held-out views with 8-bit RGB predictions. See `test/iteration_<step>/metrics.json` and `per_view.json`. The first LPIPS evaluation downloads VGG and LPIPS weights if uncached. Use `python evaluate.py -m OUTPUT --skip-lpips` for an offline PSNR/SSIM run. Without `--iteration`, evaluation covers every saved PLY.

## EffGS hyperparameters

Pass each option with a leading `--`. These settings are shared by Base, Big and city runs. For comparisons, keep the scene preset, resolution and train/test split fixed.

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

### Implementation details

The loss uses a scheduled signed difference of Gaussians on the rendered image. Density scoring uses a ground-truth mask at a fixed frequency setting of 50, together with pixel errors and a border condition. Ten views are drawn with replacement from three camera-distance groups. Densification uses integer pixel counts averaged over valid views. Growth precedes pruning, which includes size checks after the first opacity reset.

Training starts at step 2. Modulation is learned through rendering without a separate modulation penalty. PLY files store base scales. The convergence monitor and reloaded models both use unit modulation. Late pruning is scheduled at 33k, 36k, 39k and 42k if training reaches those steps.

### Automatic stopping

The monitor uses fixed training views only. It starts at `--effgs_auto_start 30000`, samples up to `--effgs_probe_views 16` views every `--effgs_check_every 500` steps and keeps `--effgs_window 4` measurements. The absolute median pairwise PSNR slope must be at most `--effgs_slope_db_per_k 0.04` dB per 1,000 steps and the spread at most `--effgs_range_db 0.08` dB. A pruning event during monitoring clears the window. Tightening either tolerance generally delays stopping.

Use `--effgs_max_iter` to set a hard cap in auto mode. The default of 0 leaves training uncapped. A cap exit is recorded separately from convergence. Use `--effgs_no_save_control` to skip the first probe export.

## Acknowledgments and licensing

This implementation builds on 3D Gaussian Splatting and FastGS, including the Compact Box rasterization rule. The repository retains its [MIT license](LICENSE) for original EffGS contributions. Inria-derived code is subject to the [Gaussian Splatting license](LICENSE_ORIGINAL.md). See the [FastGS license](licenses/FASTGS_LICENSE) and the licenses shipped with each extension.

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
