import json
import math
import time
from collections import deque
from itertools import combinations
from pathlib import Path
from statistics import median


class EffGSPlateau:
    def __init__(self, window=4, slope_db_per_k=0.04, range_db=0.08):
        if window < 3 or not all(math.isfinite(x) and x > 0 for x in (slope_db_per_k, range_db)):
            raise ValueError("invalid plateau settings")
        self.points = deque(maxlen=window)
        self.slope_limit = slope_db_per_k
        self.range_limit = range_db
        self.last_step = None
        self.slope = self.spread = None

    def update(self, step, value, reset=False):
        if not math.isfinite(value):
            raise ValueError("non-finite training PSNR")
        if self.last_step is not None and step <= self.last_step:
            raise ValueError("probe steps must increase")
        self.last_step = step
        self.slope = self.spread = None
        if reset:
            self.points.clear()
            return False
        self.points.append((step, value))
        if len(self.points) < self.points.maxlen:
            return False
        self.slope = median(
            1000.0 * (y2 - y1) / (t2 - t1) for (t1, y1), (t2, y2) in combinations(self.points, 2)
        )
        ys = [v for _, v in self.points]
        self.spread = max(ys) - min(ys)
        return abs(self.slope) <= self.slope_limit and self.spread <= self.range_limit


def effgs_stop_reason(converged, step, limit):
    if converged:
        return "plateau"
    if limit and step >= limit:
        return "cap"
    return "continue"


class EffGSExportScale:
    def __init__(self, model):
        self.model = model
        self.effgs_gamma = model._effgs_beta.new_ones(model._effgs_beta.shape)

    def __getattr__(self, name):
        return getattr(self.model, name)


class EffGSMonitor:
    def __init__(self, scene, options, background, renderer):

        self.scene, self.opt = scene, options
        self.bg, self.render = background, renderer
        self.path = Path(scene.model_path)
        self.start = options.effgs_auto_start
        self.limit = options.effgs_max_iter or None
        self.every = options.effgs_check_every
        self.rule = EffGSPlateau(
            options.effgs_window, options.effgs_slope_db_per_k, options.effgs_range_db
        )
        if (
            self.every <= 0
            or (self.limit is not None and self.limit <= self.start)
            or options.effgs_probe_views < 1
        ):
            raise ValueError("invalid monitoring schedule")
        cams = sorted(scene.getTrainCameras(), key=lambda c: c.image_name)
        n = min(len(cams), options.effgs_probe_views)
        if n == 0:
            raise ValueError("empty training split")
        self.cams = [cams[((2 * i + 1) * len(cams)) // (2 * n)] for i in range(n)]
        self.names = [c.image_name for c in self.cams]
        self.checks = 0
        self.last_prune = None
        self.seconds = 0.0
        self.snapshot_seconds = 0.0
        self.save_control = options.effgs_save_control
        self.config = dict(
            start=self.start,
            max_iter=self.limit,
            check_every=self.every,
            window=options.effgs_window,
            slope_db_per_k=options.effgs_slope_db_per_k,
            range_db=options.effgs_range_db,
            training_views=self.names,
            save_control=self.save_control,
        )
        (self.path / "monitor.json").write_text(json.dumps(self.config, indent=2))

    def check(self, step, model, core_s, pruned):
        import torch

        if pruned:
            self.last_prune = step
        if step < self.start or (step != self.limit and (step - self.start) % self.every):
            return False
        torch.cuda.synchronize()
        t = time.monotonic()
        read_only = EffGSExportScale(model)
        scores = []
        for cam in self.cams:
            im = self.render(cam, read_only, self.opt, self.bg, self.opt.effgs_box_factor)[
                "render"
            ].clamp(0, 1)
            mse = (im - cam.original_image[:3].to(im.device)).square().mean()
            scores.append(-10 * torch.log10(mse.clamp_min(1e-12)))
        scores = torch.stack(scores).cpu().tolist()
        value = sum(scores) / len(scores)
        was_reset = self.last_prune is not None
        stop = self.rule.update(step, value, reset=was_reset)
        reason = effgs_stop_reason(stop, step, self.limit)
        rec = dict(
            step=step,
            psnr=value,
            slope_db_per_k=self.rule.slope,
            range_db=self.rule.spread,
            reset_at=self.last_prune,
            reason=reason,
            GS=int(model._xyz.shape[0]),
            core_s=core_s,
            per_camera=scores,
        )
        self.last_prune = None
        self.checks += 1
        print("PROBE", step, value, self.rule.slope, self.rule.spread, reason, flush=True)
        rec["check_s"] = time.monotonic() - t
        self.seconds += rec["check_s"]
        with (self.path / "trace.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if step == self.start and self.save_control or reason != "continue":
            t = time.monotonic()
            self.scene.save(step)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t
            if step == self.start:
                self.snapshot_seconds = elapsed
            if reason != "continue":
                summary = dict(
                    GS=int(model._xyz.shape[0]),
                    config=self.config,
                    checks=self.checks,
                    step=step,
                    reason=reason,
                    core_s=core_s,
                    monitor_s=self.seconds,
                    train_s=core_s + self.seconds,
                    save_control_s=self.snapshot_seconds,
                    save_final_s=elapsed,
                )
                (self.path / "stop.json").write_text(json.dumps(summary, indent=2))
                return True
        return False
