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

import math

import torch
from diff_gaussian_rasterization_effgs import (
    EffGSRasterizationSettings,
    EffGSRasterizer,
)

from scene.gaussian_model import GaussianModel


def render_effgs(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    effgs_box_factor,
    scaling_modifier=1.0,
    effgs_count_pixels=None,
    effgs_pixel_mask=None,
):

    screenspace_points = (
        torch.zeros(
            (pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda"
        )
        + 0
    )
    if screenspace_points.requires_grad:
        screenspace_points.retain_grad()

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if effgs_pixel_mask is None:
        effgs_pixel_mask = torch.zeros(
            int(viewpoint_camera.image_height) * int(viewpoint_camera.image_width),
            dtype=torch.int,
            device="cuda",
        )

    raster_settings = EffGSRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        effgs_box_factor=effgs_box_factor,
        prefiltered=False,
        debug=pipe.debug,
        effgs_count_pixels=effgs_count_pixels,
        effgs_pixel_mask=effgs_pixel_mask,
    )

    rasterizer = EffGSRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    scales = pc.get_scaling * pc.effgs_gamma
    rotations = pc.get_rotation
    dc, shs = pc.get_features_dc, pc.get_features_rest
    colors_precomp = cov3D_precomp = None
    rendered_image, radii, effgs_pixel_counts, depth_image = rasterizer(
        means3D=means3D,
        means2D=means2D,
        dc=dc,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )

    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": (radii > 0).nonzero(),
        "radii": radii,
        "effgs_pixel_counts": effgs_pixel_counts,
        "depth": depth_image,
    }
