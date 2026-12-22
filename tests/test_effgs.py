import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from config import parse_args
from effgs_stop import EffGSExportScale
from scene import effgs_split_info
from scene.gaussian_model import GaussianModel
from utils.image_utils import effgs_g1_loss_mask


def effgs_fixture(device="cpu"):
    m = GaussianModel(1)
    for key, data in dict(
        _xyz=[[0.0, 0.0, 2.0], [0.1, 0.0, 2.0], [-0.1, 0.0, 2.0], [0.0, 0.1, 2.0]],
        _effgs_beta=[[0.0], [0.1], [0.2], [0.3]],
        _rotation=[[1.0, 0.0, 0.0, 0.0]] * 4,
        _scaling=[[-2.0] * 3, [-9.0] * 3, [-2.0] * 3, [-2.0] * 3],
        _opacity=[[-8.0], [1.0], [1.0], [-8.0]],
        _features_dc=torch.ones(4, 1, 3),
        _features_rest=torch.zeros(4, 3, 3),
    ).items():
        setattr(m, key, torch.nn.Parameter(torch.as_tensor(data, device=device)))
    m.max_radii2D = torch.zeros(4, device=device)
    m.spatial_lr_scale = 1.0
    return m


class TestEffGS(unittest.TestCase):
    def test_frequency(self):
        x = torch.zeros(1, 3, 20, 25)
        self.assertTrue(effgs_g1_loss_mask(x, 35, 0.2).all())
        self.assertFalse(effgs_g1_loss_mask(x, 65, 0.2).any())

    def test_defaults(self):
        args = parse_args(["-s", "room"])
        self.assertEqual((args.preset, args.iterations), ("base", "auto"))
        self.assertEqual(
            (
                args.effgs_auto_start,
                args.effgs_check_every,
                args.effgs_probe_views,
                args.effgs_window,
            ),
            (30000, 500, 16, 4),
        )
        self.assertEqual(
            (args.effgs_slope_db_per_k, args.effgs_range_db, args.effgs_max_iter), (0.04, 0.08, 0)
        )
        self.assertEqual(
            (args.effgs_freq_scale, args.effgs_gamma_strength, args.effgs_reset_interval),
            (0.2, 0.1, 1000),
        )
        self.assertTrue(args.effgs_save_control)

    def test_budgets(self):
        for preset, interval, grad in [("base", 500, 0.0008), ("big", 100, 0.0003)]:
            for steps in ("auto", 30000, 35000):
                args = parse_args(["-s", "garden", "--preset", preset, "--iterations", str(steps)])
                self.assertEqual(
                    (args.iterations, args.densification_interval, args.effgs_split_grad),
                    (steps, interval, grad),
                )
                self.assertEqual(
                    (args.effgs_sh_lr, args.effgs_error_threshold, args.effgs_schedule_steps),
                    (0.02, 0.06, 30000),
                )

    def test_probe(self):
        m = effgs_fixture()
        m.training_setup(parse_args(["-s", "room"]))
        gamma = m.effgs_gamma.detach().clone()
        torch.testing.assert_close(EffGSExportScale(m).effgs_gamma, torch.ones_like(gamma))
        torch.testing.assert_close(m.effgs_gamma, gamma)
        self.assertFalse(torch.equal(gamma, torch.ones_like(gamma)))

    def test_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "point_cloud.ply")
            m = effgs_fixture()
            m.training_setup(parse_args(["-s", "room"]))
            m.save_ply(path)
            reloaded = GaussianModel(1)
            reloaded.load_ply(path, device="cpu")
            torch.testing.assert_close(reloaded.get_scaling * reloaded.effgs_gamma, m.get_scaling)
            torch.testing.assert_close(reloaded.get_features, m.get_features)

    def test_colmap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "room"
            sparse = root / "sparse" / "0"
            sparse.mkdir(parents=True)
            (root / "images_2").mkdir()
            (sparse / "cameras.txt").write_text("1 PINHOLE 320 240 100 100 160 120\n")
            with (sparse / "images.txt").open("w") as f:
                for i in reversed(range(10)):
                    (root / "images_2" / f"{i}.png").touch()
                    f.write(f"{i + 1} 1 0 0 0 {i} 0 0 1 {i}.png\n\n")
            args = parse_args(["-s", str(root)])
            self.assertEqual(args.images, "images_2")
            self.assertEqual([x[0].stem for x in effgs_split_info(args, "test")], ["0", "8"])
            self.assertEqual(len(effgs_split_info(args, "train")), 8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        from gaussian_renderer import render_effgs
        from utils.graphics_utils import getProjectionMatrix

        model = effgs_fixture("cuda")
        args = parse_args(["-s", "room", "--debug"])
        cam = SimpleNamespace(
            FoVx=1.0,
            FoVy=1.0,
            image_height=64,
            image_width=64,
            world_view_transform=torch.eye(4, device="cuda"),
            full_proj_transform=getProjectionMatrix(0.01, 100.0, 1.0, 1.0).T.cuda(),
            camera_center=torch.zeros(3, device="cuda"),
        )
        pack = render_effgs(
            cam,
            model,
            args,
            torch.zeros(3, device="cuda"),
            args.effgs_box_factor,
            effgs_count_pixels=True,
            effgs_pixel_mask=torch.ones(64, 64, device="cuda", dtype=torch.int32),
        )
        self.assertTrue(pack["effgs_pixel_counts"].sum() > 0)
        pack["render"].mean().backward()
        self.assertTrue(torch.isfinite(model._effgs_beta.grad).all())
        self.assertEqual(pack["viewspace_points"].grad.shape, (4, 4))
