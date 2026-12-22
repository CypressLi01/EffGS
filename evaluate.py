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


import argparse
import json
from pathlib import Path


def effgs_evaluate(
    model_path, iteration=None, skip_lpips=False, save_images=False, source_path=None
):
    import torch
    from tqdm import tqdm

    from gaussian_renderer import render_effgs
    from scene import Camera, effgs_split_info
    from scene.gaussian_model import GaussianModel
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    root = Path(model_path)
    args = argparse.Namespace(**json.loads((root / "config.json").read_text()))
    if source_path:
        args.source_path = source_path
    entries = effgs_split_info(args, "test")
    if not entries:
        raise ValueError("No test views")
    files = sorted(
        (root / "point_cloud").glob("iteration_*/point_cloud.ply"),
        key=lambda f: int(f.parent.name.split("_")[-1]),
    )
    if iteration is not None:
        files = [f for f in files if f.parent.name == "iteration_" + str(iteration)]
    if not files:
        raise FileNotFoundError("No matching PLY in " + str(root))
    metric = None
    if not skip_lpips:
        from lpipsPyTorch.modules.lpips import LPIPS

        metric = LPIPS("vgg").cuda().eval()
    bg = torch.zeros(3, device="cuda")
    with torch.no_grad():
        for file in files:
            model = GaussianModel(args.sh_degree)
            model.load_ply(str(file))
            step = file.parent.name
            dest = root / "test" / step
            dest.mkdir(parents=True, exist_ok=True)
            views = {}
            for item in tqdm(entries, desc=step):
                cam = Camera(item, args)
                image = render_effgs(cam, model, args, bg, args.effgs_box_factor)["render"]
                pred = (image * 255 + 0.5).clamp(0, 255).floor().div(255).unsqueeze(0)
                gt = cam.original_image.cuda().unsqueeze(0)
                v = dict(PSNR=psnr(pred, gt).mean().item(), SSIM=ssim(pred, gt).item())
                if metric is not None:
                    v["LPIPS"] = metric(pred, gt).mean().item()
                views[cam.image_name] = v
                if save_images:
                    from torchvision.utils import save_image

                    save_image(pred, str(dest / (cam.image_name + ".png")))
            result = {
                key: sum(row[key] for row in views.values()) / len(views)
                for key in next(iter(views.values()))
            }
            result.update(GS=len(model.get_xyz), views=len(views))
            (dest / "metrics.json").write_text(json.dumps(result, indent=2))
            (dest / "per_view.json").write_text(json.dumps(views, indent=2))
            print(step, result)
            del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate EffGS point clouds")
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("-s", "--source_path", help="Override dataset location")
    p.add_argument("--iteration", type=int)
    p.add_argument("--skip-lpips", action="store_true")
    p.add_argument("--save-images", action="store_true")
    effgs_evaluate(**vars(p.parse_args()))
