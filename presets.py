EFFGS_PRESETS = {
    "base": {
        "bicycle": {"effgs_split_grad": 0.0012},
        "flowers": {"effgs_split_grad": 0.0015, "effgs_split_ratio": 0.005},
        "garden": {"effgs_sh_lr": 0.02, "effgs_error_threshold": 0.06, "effgs_split_grad": 0.0008},
        "stump": {"effgs_split_grad": 0.0015, "effgs_split_ratio": 0.004},
        "treehill": {"effgs_split_grad": 0.002, "effgs_split_ratio": 0.01},
        "room": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0008},
        "counter": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0008},
        "kitchen": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0006},
        "bonsai": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0006},
        "truck": {"effgs_sh_lr": 0.04, "effgs_split_grad": 0.0009, "effgs_box_factor": 0.7},
        "train": {
            "effgs_sh_lr": 0.042,
            "effgs_split_grad": 0.0015,
            "effgs_split_ratio": 0.01,
            "effgs_box_factor": 0.7,
        },
        "playroom": {"effgs_sh_lr": 0.0015, "effgs_split_ratio": 0.003, "effgs_box_factor": 0.7},
        "drjohnson": {
            "effgs_sh_lr": 0.0025,
            "effgs_split_grad": 0.0012,
            "effgs_split_ratio": 0.013,
            "effgs_box_factor": 0.7,
        },
    },
    "big": {
        "bicycle": {"effgs_split_grad": 0.0008},
        "flowers": {"effgs_split_grad": 0.001, "effgs_split_ratio": 0.005},
        "garden": {"effgs_sh_lr": 0.02, "effgs_error_threshold": 0.06, "effgs_split_grad": 0.0003},
        "stump": {"effgs_split_grad": 0.001, "effgs_split_ratio": 0.004},
        "treehill": {"effgs_split_grad": 0.0018, "effgs_split_ratio": 0.01},
        "room": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0004},
        "counter": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0004},
        "kitchen": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0002},
        "bonsai": {"effgs_sh_lr": 0.02, "effgs_split_grad": 0.0002},
        "truck": {"effgs_sh_lr": 0.04, "effgs_split_grad": 0.0004, "effgs_box_factor": 0.7},
        "train": {
            "effgs_sh_lr": 0.042,
            "effgs_split_grad": 0.0004,
            "effgs_split_ratio": 0.015,
            "effgs_box_factor": 0.7,
        },
        "playroom": {
            "effgs_sh_lr": 0.0015,
            "effgs_split_grad": 0.0005,
            "effgs_split_ratio": 0.003,
            "effgs_box_factor": 0.7,
        },
        "drjohnson": {
            "effgs_dc_lr": 0.0005,
            "effgs_sh_lr": 0.0025,
            "effgs_split_grad": 0.0005,
            "effgs_split_ratio": 0.005,
            "effgs_box_factor": 0.7,
        },
    },
}
EFFGS_CITY = dict(
    effgs_sh_lr=0.042,
    effgs_split_ratio=0.015,
    effgs_box_factor=0.7,
    effgs_split_grad=0.0004,
    densify_until_iter=20000,
)
EFFGS_OUTDOOR = {"bicycle", "flowers", "garden", "stump", "treehill"}
EFFGS_INDOOR = {"room", "counter", "kitchen", "bonsai"}


def effgs_profile(scene, preset):
    values = dict(
        effgs_dc_lr=0.0025,
        effgs_sh_lr=0.005,
        effgs_error_threshold=0.1,
        effgs_split_grad=0.0012,
        effgs_clone_grad=0.0002,
        effgs_split_ratio=0.001,
        effgs_box_factor=0.5,
        densify_until_iter=15000,
        densification_interval=500 if preset == "base" else 100,
    )
    values.update(EFFGS_CITY if preset == "city" else EFFGS_PRESETS[preset].get(scene, {}))
    return values
