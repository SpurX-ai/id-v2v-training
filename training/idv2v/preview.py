"""Fixed validation input and animated TensorBoard previews without optional moviepy."""

from __future__ import annotations
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from tensorboard.compat.proto.summary_pb2 import Summary
from .data import atomic_json, sha256


def fixed_input(paths, manifest, run, steps=16, seed=42):
    """Persist the first full validation window and reject changed comparison inputs."""
    if not paths:
        raise ValueError("A validation window is required for fixed video previews")
    path = Path(sorted(paths)[0])
    sample = torch.load(path, map_location="cpu", weights_only=True)
    if sample["split"] != "validation" or not sample.get("inference_controls"):
        raise ValueError("Preview requires validation inference controls")
    rows = json.loads(Path(manifest).read_text())["included"]
    row = next(row for row in rows if row["clip"] == sample["clip"])
    rate = row["video_metadata"].get("avg_frame_rate") or row["video_metadata"].get(
        "r_frame_rate"
    )
    if rate:
        parts = str(rate).split("/")
        fps = float(parts[0]) / (float(parts[1]) if len(parts) == 2 else 1)
    else:
        raise ValueError("Source frame rate is missing from the manifest")
    if not 0 < fps <= 120:
        raise ValueError("Invalid source frame rate")
    config = {
        "window": str(path.resolve()),
        "window_sha256": sha256(path),
        "prompt_sha256": sha256(path.parent / "prompt.pt"),
        "clip": sample["clip"],
        "source_video": row["video"],
        "source_frame_indices": sample["source_frame_indices"],
        "prompt": row["caption"],
        "negative_prompt": "",
        "seed": seed,
        "inference_steps": steps,
        "guidance_scale": 5.0,
        "fps": fps,
        "control_mode": "original_objects_normal_depth",
    }
    record = Path(run) / "preview-input.json"
    if record.exists() and json.loads(record.read_text()) != config:
        raise ValueError(
            "Fixed preview input/settings changed; use a different run name"
        )
    if not record.exists():
        atomic_json(record, config)
    return path, config


def animated_summary(writer, tag, frames, step, fps):
    """TensorBoard's video format is an animated GIF in an image summary."""
    images = [Image.fromarray(frame) for frame in frames]
    buffer = io.BytesIO()
    try:
        images[0].save(
            buffer,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=max(10, round(1000 / fps)),
            loop=0,
            optimize=False,
        )
        payload = buffer.getvalue()
        summary = Summary(
            value=[
                Summary.Value(
                    tag=tag,
                    image=Summary.Image(
                        height=frames.shape[1],
                        width=frames.shape[2],
                        colorspace=3,
                        encoded_image_string=payload,
                    ),
                )
            ]
        )
        writer.file_writer.add_summary(summary, step)
        return payload
    finally:
        for image in images:
            image.close()


def write_mp4(path, frames, fps):
    height, width = frames.shape[1:3]
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        input=frames.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(
            "Preview MP4 encode failed: "
            + result.stderr.decode(errors="replace")[:1000]
        )


def log_video(decoded, sample, path, writer, step, root, config):
    indices = sample["source_frame_indices"]
    if len(decoded) != len(indices):
        raise ValueError("Generated and source frame counts differ")
    saved = Path(root) / "previews"
    saved.mkdir(parents=True, exist_ok=True)
    generated = []
    comparison = []
    # Preserve non-16:9 inputs and keep online previews at the 512 training scale.
    height, width = decoded.shape[1:3]
    bound = 512 if sample.get("pixel_size") else 640
    scale = min(1, bound / max(width, height))
    display = (
        max(2, round(width * scale / 2) * 2),
        max(2, round(height * scale / 2) * 2),
    )
    tile = (max(2, round(display[0] / 4) * 2), max(2, round(display[1] / 4) * 2))
    for frame, index in zip(decoded, indices):
        with Image.open(Path(path).parent / f"rgb-{index:06d}.png") as source:
            with Image.fromarray(frame) as result:
                left = np.array(source.convert("RGB").resize(tile))
                right = np.array(result.resize(tile))
                generated.append(np.array(result.resize(display)))
                comparison.append(np.concatenate([left, right], axis=1))
    generated = np.stack(generated)
    comparison = np.stack(comparison)
    for tag, frames in [
        ("generated_video", generated),
        ("source_left_generated_right_video", comparison),
    ]:
        payload = animated_summary(
            writer, "validation/" + tag, frames, step, config["fps"]
        )
        (saved / f"step-{step:06d}-{tag}.gif").write_bytes(payload)
    write_mp4(saved / f"step-{step:06d}-generated.mp4", decoded, config["fps"])
    write_mp4(saved / f"step-{step:06d}-comparison.mp4", comparison, config["fps"])
    sheet = np.concatenate(
        comparison[np.linspace(0, len(decoded) - 1, 6, dtype=int)], axis=0
    )
    Image.fromarray(sheet).save(saved / f"step-{step:06d}.png")
    writer.add_image(
        "validation/source_left_generated_right", sheet, step, dataformats="HWC"
    )
    metadata = {
        **config,
        "optimizer_step": step,
        "frames": len(decoded),
        "pixel_size": [height, width],
    }
    atomic_json(saved / f"step-{step:06d}.json", metadata)
    writer.add_text(
        "validation/fixed_video_settings",
        json.dumps(metadata, ensure_ascii=False, indent=2),
        step,
    )
    writer.flush()


def preview(model, sample, prompt, path, models, writer, step, root, config):
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), torch.random.fork_rng(devices=[device]):
            controls = [c.to(device) for c in sample["inference_controls"]]
            pos = prompt["prompt"].to(device)
            neg = prompt["empty"].to(device)
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                models / "wan/scheduler", local_files_only=True
            )
            scheduler.set_timesteps(config["inference_steps"], device=device)
            generator = torch.Generator(device=device).manual_seed(config["seed"])
            z = torch.randn(
                sample["target"].shape,
                generator=generator,
                device=device,
                dtype=torch.bfloat16,
            )
            for timestep in scheduler.timesteps:
                t = timestep.expand(z.shape[0])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    positive = model(z, t, pos, control_hidden_states=controls).sample
                    negative = model(z, t, neg, control_hidden_states=controls).sample
                prediction = negative + config["guidance_scale"] * (positive - negative)
                z = scheduler.step(prediction, timestep, z, return_dict=False)[0]
            # Release inference activations before decoding the complete video.
            del positive, negative, prediction, controls, pos, neg
            vae = (
                AutoencoderKLWan.from_pretrained(
                    models / "wan",
                    subfolder="vae",
                    torch_dtype=torch.float32,
                    local_files_only=True,
                )
                .to(device)
                .eval()
            )
            vae.enable_tiling()
            mean = z.new_tensor(vae.config.latents_mean)[None, :, None, None, None]
            std = z.new_tensor(vae.config.latents_std)[None, :, None, None, None]
            decoded = vae.decode((z * std + mean).float()).sample
            if not torch.isfinite(decoded).all():
                raise ValueError("Nonfinite validation output")
            decoded = (
                ((decoded.clamp(-1, 1) + 1) * 127.5)
                .byte()
                .cpu()[0]
                .permute(1, 2, 3, 0)
                .numpy()
            )
            del vae, z, mean, std
        log_video(decoded, sample, path, writer, step, root, config)
    finally:
        model.train(was_training)
        torch.cuda.empty_cache()
