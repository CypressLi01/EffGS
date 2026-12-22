#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-python3}"
export MAX_JOBS="${MAX_JOBS:-2}"
"$python_bin" - <<'PY'
import torch
from torch.utils.cpp_extension import CUDA_HOME
from pathlib import Path
if not CUDA_HOME or not (Path(CUDA_HOME)/"bin"/"nvcc").is_file():
    raise SystemExit("Set CUDA_HOME to the toolkit directory containing bin/nvcc.")
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device visible. Check the driver and PyTorch environment.")
print(torch.__version__,torch.version.cuda,CUDA_HOME,torch.cuda.get_device_name(0))
PY
options=()
if [[ -n "${EFFGS_EXT_DIR:-}" ]]; then
  options+=(--target "$EFFGS_EXT_DIR")
  export PYTHONPATH="$EFFGS_EXT_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi
"$python_bin" -m pip install "${options[@]}" --no-deps --no-build-isolation ./submodules/simple-knn ./submodules/fused-ssim ./submodules/diff-gaussian-rasterization_effgs
"$python_bin" -c 'import torch; from simple_knn._C import distCUDA2; from fused_ssim import fused_ssim; from diff_gaussian_rasterization_effgs import EffGSRasterizer; print("CUDA extensions ready")'
