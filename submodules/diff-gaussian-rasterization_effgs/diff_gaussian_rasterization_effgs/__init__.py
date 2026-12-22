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

from typing import NamedTuple

import torch
import torch.nn as nn

from . import _C


def effgs_rasterize(
    means3D,
    means2D,
    dc,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
):
    return _EffGSRasterize.apply(
        means3D,
        means2D,
        dc,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    )


class _EffGSRasterize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        dc,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):

        effgs_count_pixels = raster_settings.effgs_count_pixels
        if effgs_count_pixels is None:
            effgs_count_pixels = False

        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.effgs_pixel_mask,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            dc,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.effgs_box_factor,
            raster_settings.prefiltered,
            raster_settings.debug,
            effgs_count_pixels,
        )

        (
            num_rendered,
            num_buckets,
            color,
            radii,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            sampleBuffer,
            effgs_pixel_counts,
            inv_depth,
        ) = _C.effgs_rasterize(*args)

        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.num_buckets = num_buckets
        ctx.save_for_backward(
            colors_precomp,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            radii,
            dc,
            sh,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            sampleBuffer,
        )
        return color, radii, effgs_pixel_counts, inv_depth

    @staticmethod
    def backward(ctx, grad_out_color, _, g_metric, grad_out_depth):

        num_rendered = ctx.num_rendered
        num_buckets = ctx.num_buckets
        raster_settings = ctx.raster_settings
        (
            colors_precomp,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            radii,
            dc,
            sh,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            sampleBuffer,
        ) = ctx.saved_tensors

        args = (
            raster_settings.bg,
            means3D,
            radii,
            colors_precomp,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            grad_out_color,
            grad_out_depth,
            dc,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            geomBuffer,
            num_rendered,
            binningBuffer,
            imgBuffer,
            num_buckets,
            sampleBuffer,
            raster_settings.debug,
        )

        (
            grad_means2D,
            grad_colors_precomp,
            grad_opacities,
            grad_means3D,
            grad_cov3Ds_precomp,
            grad_dc,
            grad_sh,
            grad_scales,
            grad_rotations,
        ) = _C.effgs_rasterize_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_dc,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
        )

        return grads


class EffGSRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    effgs_box_factor: float
    prefiltered: bool
    debug: bool
    effgs_count_pixels: bool
    effgs_pixel_mask: torch.Tensor


class EffGSRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def effgsMarkVisible(self, positions):

        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.effgs_mark_visible(
                positions, raster_settings.viewmatrix, raster_settings.projmatrix
            )

        return visible

    def forward(
        self,
        means3D,
        means2D,
        opacities,
        dc=None,
        shs=None,
        colors_precomp=None,
        scales=None,
        rotations=None,
        cov3D_precomp=None,
    ):

        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (
            shs is not None and colors_precomp is not None
        ):
            raise Exception("Please provide exactly one of either SHs or precomputed colors!")

        if ((scales is None or rotations is None) and cov3D_precomp is None) or (
            (scales is not None or rotations is not None) and cov3D_precomp is not None
        ):
            raise Exception(
                "Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!"
            )

        if dc is None:
            dc = means3D.new_empty(0)
        if shs is None:
            shs = means3D.new_empty(0)
        if colors_precomp is None:
            colors_precomp = means3D.new_empty(0)

        if scales is None:
            scales = means3D.new_empty(0)
        if rotations is None:
            rotations = means3D.new_empty(0)
        if cov3D_precomp is None:
            cov3D_precomp = means3D.new_empty(0)

        return effgs_rasterize(
            means3D,
            means2D,
            dc,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
        )
