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


import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData
from tqdm import tqdm

from scene import colmap_loader as colmap
from utils.graphics_utils import (
    BasicPointCloud,
    focal2fov,
    getProjectionMatrix,
    getWorld2View2,
)


def point_cloud(folder):
    source = folder / "points3D.ply"
    if source.is_file():
        v = PlyData.read(str(source))["vertex"]
        xyz = np.column_stack([v[k] for k in ("x", "y", "z")])
        rgb = np.column_stack([v[k] for k in ("red", "green", "blue")])
    elif (folder / "points3D.bin").is_file():
        xyz, rgb, _ = colmap.read_points3D_binary(str(folder / "points3D.bin"))
    else:
        xyz, rgb, _ = colmap.read_points3D_text(str(folder / "points3D.txt"))
    if len(xyz) < 4 or not np.isfinite(xyz).all():
        raise ValueError("Invalid initial cloud in " + str(folder))
    return BasicPointCloud(xyz.astype(np.float32), rgb / 255.0, None)


def effgs_split_info(args, split):
    root = Path(args.source_path)
    if args.native_split:
        root = root / split
    folder = root / "sparse" / "0"
    if (folder / "images.bin").is_file():
        views = colmap.read_extrinsics_binary(str(folder / "images.bin"))
        intr = colmap.read_intrinsics_binary(str(folder / "cameras.bin"))
    else:
        views = colmap.read_extrinsics_text(str(folder / "images.txt"))
        intr = colmap.read_intrinsics_text(str(folder / "cameras.txt"))
    items = []
    for v in views.values():
        image = root / args.images / Path(v.name).name
        if not image.is_file():
            raise FileNotFoundError(image)
        params = intr[v.camera_id]
        if params.model not in ("SIMPLE_PINHOLE", "PINHOLE"):
            raise ValueError("Undistort the images first, got " + params.model)
        items.append((image, params, colmap.qvec2rotmat(v.qvec).T, np.array(v.tvec)))
    if not items or len({it[0].stem for it in items}) != len(items):
        raise ValueError("Expected a nonempty split with unique image stems in " + str(root))
    items = sorted(items, key=lambda it: it[0].stem)
    if not args.native_split:
        items = [v for i, v in enumerate(items) if (i % 8 == 0) == (split == "test")]
    return items


class Camera:
    def __init__(self, entry, args):
        path, intr, R, T = entry
        self.image_name = path.stem
        with Image.open(path) as image:
            factor = (
                (
                    (4 if image.size == (4608, 3456) else 1)
                    if args.preset == "city"
                    else (max(1, image.width / 1600) if args.images == "images" else 1)
                )
                if args.resolution == "auto"
                else int(args.resolution)
            )
            size = tuple(round(s / factor) for s in image.size)
            if min(size) * args.effgs_freq_scale < 1:
                raise ValueError("Image too small for DoG after resizing " + str(path))
            rgb = image.convert("RGB")
            if size != rgb.size:
                rgb = rgb.resize(size, Image.Resampling.BICUBIC)
            self._rgb8 = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)
        if args.preset != "city":
            self._rgb8 = self._rgb8.cuda()
        self.image_width, self.image_height = size
        self.FoVx = focal2fov(intr.params[0], intr.width)
        self.FoVy = focal2fov(intr.params[1 if intr.model == "PINHOLE" else 0], intr.height)
        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        proj = (
            getProjectionMatrix(znear=0.01, zfar=100.0, fovX=self.FoVx, fovY=self.FoVy)
            .transpose(0, 1)
            .cuda()
        )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(proj.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    @property
    def original_image(self):
        return self._rgb8.float() / 255.0


class Scene:
    def __init__(self, args, model):
        self.gaussians = model
        self.model_path = args.model_path
        train = effgs_split_info(args, "train")
        if len(train) < 3:
            raise ValueError("Scene sampling requires at least 3 training views")

        test = (
            effgs_split_info(args, "test")
            if not args.native_split or (Path(args.source_path) / "test").is_dir()
            else []
        )
        if args.evaluate and not test:
            raise ValueError("--evaluate requires test views")
        centers = np.hstack([np.linalg.inv(getWorld2View2(R, T))[:3, 3:4] for _, _, R, T in train])
        self.cameras_extent = 1.1 * np.max(
            np.linalg.norm(centers - centers.mean(1, keepdims=True), axis=0, keepdims=True)
        )
        if not self.cameras_extent > 0:
            raise ValueError("Training cameras need distinct centers")
        random.shuffle(train)
        random.shuffle(test)
        self.cameras = [Camera(x, args) for x in tqdm(train, desc="Training images")]
        sizes = sorted({(cam.image_width, cam.image_height) for cam in self.cameras})
        print("Training sizes", sizes, "train", len(train), "test", len(test), flush=True)
        model.create_from_pcd(
            point_cloud(
                Path(args.source_path) / ("train" if args.native_split else "") / "sparse" / "0"
            ),
            self.cameras_extent,
        )

    def getTrainCameras(self):
        return self.cameras

    def save(self, step):
        path = (
            Path(self.model_path) / "point_cloud" / ("iteration_" + str(step)) / "point_cloud.ply"
        )
        self.gaussians.save_ply(str(path))
