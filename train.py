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


import json
import random
import time
from itertools import count
from pathlib import Path

from config import parse_args
from effgs_stop import EffGSMonitor


def effgs_g1_update(step, model, scene, args, bg, package):
    import torch

    from utils.effgs_g1 import effgs_g1_scores, effgs_g1_views

    def scores(densify):
        views = effgs_g1_views(scene.getTrainCameras())
        return effgs_g1_scores(views, model, args, bg, args, DENSIFY=densify, current_freq=50)

    if step < args.densify_until_iter:
        vis = package["visibility_filter"]
        radii = package["radii"]
        model.max_radii2D[vis] = torch.max(model.max_radii2D[vis], radii[vis])
        model.add_densification_stats(package["viewspace_points"], vis)
        if step > args.densify_from_iter and step % args.densification_interval == 0:
            importance, pruning, active = scores(True)
            model.effgs_g1_densify_and_prune(
                max_screen_size=20 if step > args.opacity_reset_interval else None,
                min_opacity=0.005,
                extent=scene.cameras_extent,
                radii=radii,
                args=args,
                importance_score=importance,
                pruning_score=pruning,
                visibility_mask=active,
                iteration=step,
                effgs_min_gamma=args.effgs_min_gamma,
            )
        if step % args.opacity_reset_interval == 0:
            model.reset_opacity()
        if args.effgs_reset_interval and step % args.effgs_reset_interval == 0:
            model.effgs_reset_beta()
    if 30000 < step < 45000 and step % 3000 == 0:
        _, pruning, active = scores(False)
        model.effgs_g1_final_prune(min_opacity=0.1, pruning_score=pruning, visibility_mask=active)
        return True
    return False


def effgs_train(args):
    import numpy as np
    import torch
    from fused_ssim import fused_ssim
    from tqdm import tqdm

    from gaussian_renderer import render_effgs
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    from utils.image_utils import effgs_g1_loss_mask
    from utils.loss_utils import l1_loss

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.model_path)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            "Choose an empty model directory with -m. Refusing to mix runs in " + str(out)
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("x") as f:
        json.dump(vars(args), f, indent=2)
    model = GaussianModel(args.sh_degree)
    scene = Scene(args, model)
    model.training_setup(args)
    bg = torch.zeros(3, device="cuda")
    auto = args.iterations == "auto"
    monitor = EffGSMonitor(scene, args, bg, render_effgs) if auto else None
    limit = monitor.limit if auto else args.iterations
    pool = scene.getTrainCameras().copy()
    torch.cuda.synchronize()
    started = time.monotonic()

    first = 2
    with tqdm(total=limit, initial=first - 1, desc="Training", mininterval=1) as bar:
        for step in count(first):
            model.update_learning_rate(step)
            if step % 1000 == 0:
                model.oneupSHdegree()
            if not pool:
                pool = scene.getTrainCameras().copy()
            camera = pool.pop(random.randint(0, len(pool) - 1))
            packet = render_effgs(camera, model, args, bg, args.effgs_box_factor)
            image = packet["render"]
            target = camera.original_image.cuda()
            l1 = l1_loss(image, target)
            structural = fused_ssim(image.unsqueeze(0), target.unsqueeze(0))
            freq = min(step / args.effgs_schedule_steps, 1.0) * 100
            mask = effgs_g1_loss_mask(
                image.unsqueeze(0), freq=freq, scale_factor=args.effgs_freq_scale
            ).squeeze(0)
            loss = (
                (1.0 - args.lambda_dssim - args.effgs_lambda_freq) * l1
                + args.lambda_dssim * (1.0 - structural)
                + args.effgs_lambda_freq * l1_loss(image * mask, target * mask)
            )
            loss.backward()
            with torch.no_grad():
                pruned = effgs_g1_update(step, model, scene, args, bg, packet)
                if step % 100 == 0:
                    bar.set_postfix(
                        loss=round(loss.item(), 6), GS=len(model.get_xyz), refresh=False
                    )
                bar.update()
                if auto:
                    if pruned and step >= monitor.start:
                        monitor.last_prune = step
                    if step >= monitor.start and (
                        (step - monitor.start) % monitor.every == 0 or step == limit
                    ):
                        torch.cuda.synchronize()
                        core = (
                            time.monotonic() - started - monitor.seconds - monitor.snapshot_seconds
                        )
                        if monitor.check(step, model, core, pruned):
                            break
                elif step == limit:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - started
                    scene.save(step)
                    summary = dict(
                        step=step, reason="fixed", train_s=elapsed, GS=len(model.get_xyz)
                    )
                    (out / "stop.json").write_text(json.dumps(summary, indent=2))
                    break
                model.optimizer_step(step)
    result = json.loads((out / "stop.json").read_text())
    print(
        "Finished", result["reason"], "step", step, "Gaussians", len(model.get_xyz), "output", out
    )


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2), flush=True)
    if not args.dry_run:
        effgs_train(args)
        if args.evaluate:
            import torch

            torch.cuda.empty_cache()
            from evaluate import effgs_evaluate

            effgs_evaluate(args.model_path)
