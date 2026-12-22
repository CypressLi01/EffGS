#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="diff_gaussian_rasterization_effgs",
    packages=["diff_gaussian_rasterization_effgs"],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization_effgs._C",
            sources=[
                "effgs_cuda/rasterizer_impl.cu",
                "effgs_cuda/forward.cu",
                "effgs_cuda/backward.cu",
                "effgs_rasterize.cu",
                "ext.cpp",
            ],
            extra_compile_args={
                "nvcc": [
                    "-I"
                    + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")
                ]
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
