import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from fused_ssim import fused_ssim

from gaussian_renderer import render_effgs

from .loss_utils import l1_loss


class EffGSScoreDoG(nn.Module):
    def __init__(self, channels=1, sigma=1.0):
        super(EffGSScoreDoG, self).__init__()
        self.channels = channels
        self.sigma1 = sigma
        self.sigma2 = 2 * sigma

        kernel1 = self.effgs_kernel(int(2 * round(3 * self.sigma1) + 1), self.sigma1)
        kernel2 = self.effgs_kernel(int(2 * round(3 * self.sigma2) + 1), self.sigma2)
        self.register_buffer("weight1", kernel1)
        self.register_buffer("weight2", kernel2)

        self.padding1 = (kernel1.shape[-1] - 1) // 2
        self.padding2 = (kernel2.shape[-1] - 1) // 2

    def effgs_kernel(self, kernel_size, sigma):
        x_cord = torch.arange(kernel_size)
        x_grid = x_cord.repeat(kernel_size).view(kernel_size, kernel_size)
        y_grid = x_grid.t()
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()
        mean = (kernel_size - 1) / 2.0
        variance = sigma**2.0
        kernel = torch.exp(-(xy_grid - mean).pow(2).sum(dim=-1) / (2 * variance))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, kernel_size, kernel_size).repeat(self.channels, 1, 1, 1)

    @torch.no_grad()
    def forward(self, x):
        g1 = F.conv2d(x, self.weight1, padding=self.padding1, groups=self.channels)
        g2 = F.conv2d(x, self.weight2, padding=self.padding2, groups=self.channels)
        dog = g1 - g2
        dog = (dog - dog.min()) / (dog.max() - dog.min() + 1e-7)
        return dog


def effgs_g1_mask(image, freq=50):

    if image.size(1) == 3:
        image = torch.mean(image, dim=1, keepdim=True)

    sigma = 0.5 + (100 - freq) * 0.05
    dog_module = EffGSScoreDoG(channels=1, sigma=sigma).to(image.device)
    mask = dog_module(image)

    return (mask > 0.5).float().squeeze(0).squeeze(0)


def effgs_g1_views(cameras):

    cam_centers = torch.stack([cam.camera_center for cam in cameras])
    scene_center = cam_centers.mean(0)

    dist = torch.norm(cam_centers - scene_center, dim=1)

    sorted_idx = torch.argsort(dist)

    N = len(cameras)

    near_idx = sorted_idx[: N // 3]
    mid_idx = sorted_idx[N // 3 : 2 * N // 3]
    far_idx = sorted_idx[2 * N // 3 :]

    camlist = []

    for _ in range(3):
        idx = random.choice(near_idx).item()
        camlist.append(cameras[idx])

    for _ in range(3):
        idx = random.choice(mid_idx).item()
        camlist.append(cameras[idx])

    for _ in range(4):
        idx = random.choice(far_idx).item()
        camlist.append(cameras[idx])

    return camlist


def effgs_normalized_error(reconstructed_image, original_image):
    l1_loss = torch.mean(torch.abs(reconstructed_image - original_image), 0).detach()
    l1_loss_norm = (l1_loss - torch.min(l1_loss)) / (
        torch.max(l1_loss) - torch.min(l1_loss)
    ).clamp_min(1e-12)

    return l1_loss_norm


def effgs_photometric_loss(viewpoint_cam, image):
    gt_image = viewpoint_cam.original_image.cuda()
    Ll1 = l1_loss(image, gt_image)
    loss = (1.0 - 0.2) * Ll1 + 0.2 * (1.0 - fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)))
    return loss


def effgs_border_mask(H, W, border_width=0.1):

    mask = torch.zeros((H, W), device="cuda", dtype=torch.float32)
    h_bw = int(H * border_width)
    w_bw = int(W * border_width)

    mask[:h_bw, :] = 1.0
    mask[-h_bw:, :] = 1.0
    mask[:, :w_bw] = 1.0
    mask[:, -w_bw:] = 1.0

    return mask


def effgs_g1_scores(camlist, gaussians, pipe, bg, args, DENSIFY=False, current_freq=50):
    num_gaussians = gaussians.get_xyz.shape[0]

    full_metric_counts = torch.zeros(num_gaussians, device="cuda", dtype=torch.float32)
    full_metric_score = torch.zeros(num_gaussians, device="cuda", dtype=torch.float32)
    full_visible_counts = torch.zeros(num_gaussians, device="cuda", dtype=torch.float32)

    for view in range(len(camlist)):
        my_viewpoint_cam = camlist[view]

        render_pkg_initial = render_effgs(
            my_viewpoint_cam, gaussians, pipe, bg, args.effgs_box_factor
        )
        render_image = render_pkg_initial["render"]
        gt_image = my_viewpoint_cam.original_image.cuda()

        H, W = render_image.shape[1], render_image.shape[2]

        with torch.no_grad():
            dog_mask = effgs_g1_mask(gt_image.unsqueeze(0), freq=current_freq)
            border_mask = effgs_border_mask(H, W, border_width=0.15)
            l1_loss_norm = effgs_normalized_error(render_image, gt_image)

            border_error = (border_mask > 0.5) & (l1_loss_norm > args.effgs_error_threshold * 0.3)
            high_freq_error = (dog_mask > 0.5) & (l1_loss_norm > args.effgs_error_threshold * 0.5)
            normal_error = l1_loss_norm > args.effgs_error_threshold

            effgs_pixel_mask = (border_error | high_freq_error | normal_error).int()

        render_pkg = render_effgs(
            my_viewpoint_cam,
            gaussians,
            pipe,
            bg,
            args.effgs_box_factor,
            effgs_count_pixels=True,
            effgs_pixel_mask=effgs_pixel_mask,
        )

        accum_loss_counts = render_pkg["effgs_pixel_counts"]
        radii = render_pkg["radii"]

        visible_mask = radii > 0
        full_visible_counts[visible_mask] += 1

        if DENSIFY:
            full_metric_counts += accum_loss_counts

        photometric_loss = effgs_photometric_loss(my_viewpoint_cam, render_image)
        edge_weight = 1.0 + border_mask.mean() * 2.0
        full_metric_score += photometric_loss * accum_loss_counts * edge_weight

    mask = full_visible_counts > 0
    importance_score = None

    if DENSIFY:
        importance_score = torch.zeros(num_gaussians, device="cuda", dtype=torch.int32)

        importance_score[mask] = torch.div(
            full_metric_counts[mask], full_visible_counts[mask], rounding_mode="floor"
        ).int()

    pruning_score = torch.zeros(num_gaussians, device="cuda", dtype=torch.float32)
    if mask.any():
        valid_scores = full_metric_score[mask]
        vis_counts = full_visible_counts[mask]
        view_boost = (vis_counts - vis_counts.min()) / (vis_counts.max() - vis_counts.min() + 1e-7)
        enhanced_scores = valid_scores * (1.0 + view_boost * 0.2)
        min_s, max_s = enhanced_scores.min(), enhanced_scores.max()
        current_base_score = (enhanced_scores - min_s) / (max_s - min_s + 1e-7)

        if DENSIFY:
            pruning_score[mask] = torch.pow(current_base_score, 0.5)
        else:
            pruning_score[mask] = current_base_score

    return importance_score, pruning_score, mask
