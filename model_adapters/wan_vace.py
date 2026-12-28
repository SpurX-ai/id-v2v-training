"""Wan VACE object controls with optional H100 activation and frozen-block offload."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]


def prepare_models(assets, model):
    assets.mkdir(parents=True, exist_ok=True)
    with (assets / ".model-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "training.idv2v.download",
                "--root",
                str(assets),
                "--wan-model",
                model["variant"],
                "--include-qwen",
                "--include-sam",
            ],
            cwd=PROJECT,
            check=True,
        )


def train(root, assets, devices, model, training):
    from training.idv2v.normal_assets import normal_assets

    normal_assets()  # Validate before launching distributed workers.
    models = assets / "models"
    source = json.loads((models / "model_sources.json").read_text())["wan"]["repo"]
    if source != f"Wan-AI/Wan2.1-VACE-{model['variant']}-diffusers":
        raise ValueError("Cached model does not match the configured Wan variant")
    link = root / "models"
    if not link.exists():
        link.symlink_to(models, target_is_directory=True)
    if link.resolve() != models.resolve():
        raise ValueError("Existing run uses a different model directory")
    cli = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={len(devices)}",
    ]
    cli.extend(["--module", "--", "training.idv2v.train"])
    if model.get("h100_offload", False):
        cli.append("--h100-offload")
    clips = json.loads((root / "pipeline-config.json").read_text())
    cli.extend(
        [
            "--root",
            str(root),
            "--run",
            "finetune",
            "--online-cache",
            "--cache-only-after-first-epoch",
            "--long-edge",
            str(clips["long_edge"]),
            "--frames",
            str(clips["frames"]),
            "--train-scope",
            "controls",
            "--freeze-backbone",
            "--weight-dtype",
            "bfloat16",
            "--control-fusion",
            "sum",
            "--optimizer",
            "adafactor",
        ]
    )
    for key in (
        "epochs",
        "accumulation",
        "lr",
        "relit_steps",
        "object_batch",
        "checkpoint_every",
    ):
        cli.extend(["--" + key.replace("_", "-"), str(training[key])])
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(devices),
    )
    subprocess.run(cli, cwd=PROJECT, env=env, check=True)
