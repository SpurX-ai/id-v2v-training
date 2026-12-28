"""Prepare aligned all-object controls and Wan latent windows, with resumable frame records."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKLWan
from transformers import AutoTokenizer, UMT5EncoderModel
from torch.utils.tensorboard import SummaryWriter
from .conditioning import ObjectConditions
from .data import (
    atomic_json,
    compose_relighting,
    frames,
    masks_by_frame,
    sha256,
    split_sources,
    window_starts,
)
from .encoding import encode_window
from .cpu_pipeline import BoundedWriter, prefetch


def save_tensor(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def save_frame(dest, index, image, relit, normal, source_objects, stored_depth, record):
    # The record is the commit marker: publish it only after every output is saved.
    try:
        for name, array in (("objects", source_objects), ("normal", normal)):
            with Image.fromarray(array) as output:
                output.save(dest / f"{name}-{index:06d}.png", compress_level=1)
        image.save(dest / f"rgb-{index:06d}.png", compress_level=1)
        relit.save(dest / f"relit-{index:06d}.png", compress_level=1)
        np.save(dest / f"depth-{index:06d}.npy", stored_depth, allow_pickle=False)
        atomic_json(dest / f"frame-{index:06d}.json", record)
    finally:
        image.close()
        relit.close()


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def close_window(window):
    for images in window[2]:
        for image in images:
            image.close()


def read_window(dest, start, length, low, high, inference):
    """CPU-only loading/normalization; ownership of the images passes to the caller."""
    indices = list(range(start, start + length))
    groups = []
    window = (start, indices, groups)
    try:
        for name in ("rgb", "relit", "normal"):
            images = []
            groups.append(images)
            for i in indices:
                images.append(read_rgb(dest / f"{name}-{i:06d}.png"))
        depths = []
        groups.append(depths)
        for i in indices:
            d = np.load(dest / f"depth-{i:06d}.npy", allow_pickle=False).astype(
                np.float32
            )
            d = np.clip((d - low) / max(high - low, 1e-6) * 255, 0, 255).astype(
                np.uint8
            )
            depths.append(Image.fromarray(np.repeat(d[:, :, None], 3, axis=2)))
        source_objects = []
        groups.append(source_objects)
        if inference:
            for i in indices:
                source_objects.append(read_rgb(dest / f"objects-{i:06d}.png"))
    except BaseException:
        close_window(window)
        raise
    return window


def window_inputs(dest, starts, length, low, high, inference):
    for start in starts:
        if not (dest / f"window-{start:06d}.pt").exists():
            yield read_window(dest, start, length, low, high, inference)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--frames", type=int, default=81)
    p.add_argument("--max-clips", type=int)
    p.add_argument("--max-source-frames", type=int)
    p.add_argument("--relit-steps", type=int, default=25)
    p.add_argument("--object-batch", type=int, default=8)
    p.add_argument(
        "--io-workers",
        type=int,
        default=4,
        help="CPU save workers; 0 uses synchronous writes",
    )
    p.add_argument(
        "--prefetch",
        type=int,
        default=1,
        help="Bounded frame/window read-ahead; 0 disables it",
    )
    return p


def main():
    args = parser().parse_args()
    if args.io_workers < 0 or args.prefetch < 0:
        raise ValueError("CPU workers and prefetch must be nonnegative")
    # Each worker gets a distinct physical GPU; all internal estimators use cuda:0.
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    torch.set_num_threads(8)
    if args.height % 16 or args.width % 16 or args.frames % 4 != 1:
        raise ValueError("Wan requires H/W divisible by 16 and 4k+1 frames")
    manifest = args.root / "dataset_manifest.json"
    rows = json.loads(manifest.read_text())["included"]
    split = split_sources(rows)
    chosen = rows[args.shard :: args.shards]
    if args.max_clips:
        chosen = chosen[: args.max_clips]
    source_hashes = Path("source_hashes.json")
    config = {
        "height": args.height,
        "width": args.width,
        "frames": args.frames,
        "relit_steps": args.relit_steps,
        "object_batch": args.object_batch,
        "max_source_frames": args.max_source_frames,
        "manifest_sha256": sha256(manifest),
        "code_sha256": sha256(source_hashes) if source_hashes.exists() else None,
        "sources": json.loads((args.root / "models/model_sources.json").read_text()),
        "normal_intrinsics": "60 degree approximate FOV, no measured camera calibration",
    }
    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    cache = args.root / "cache" / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    config_file = cache / "config.json"
    if not config_file.exists():
        atomic_json(config_file, config)
    writer = SummaryWriter(
        str(args.root / "tensorboard" / f"preprocess-gpu{args.gpu}"), flush_secs=10
    )
    writer.add_text("config", json.dumps(config, indent=2))
    estimator = ObjectConditions(args.root / "models", relit_steps=args.relit_steps)
    vae = (
        AutoencoderKLWan.from_pretrained(
            args.root / "models/wan",
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        .to("cuda:0")
        .eval()
    )
    vae.enable_tiling()
    tokenizer = AutoTokenizer.from_pretrained(
        args.root / "models/wan/tokenizer", local_files_only=True
    )
    text_model = (
        UMT5EncoderModel.from_pretrained(
            args.root / "models/wan/text_encoder",
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        .to("cuda:0")
        .eval()
    )

    def text_embedding(text):
        with torch.inference_mode():
            tokens = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512,
            ).to("cuda:0")
            out = text_model(**tokens).last_hidden_state
            # Match the Wan prompt encoder's zero padding after the actual text tokens.
            length = int(tokens.attention_mask.sum())
            out[:, length:] = 0
            return out.cpu()

    empty = text_embedding("")
    completed = []
    global_frame = 0
    for clip_number, row in enumerate(chosen):
        tick = time.monotonic()
        dest = cache / row["clip"].removesuffix(".mp4")
        dest.mkdir(parents=True, exist_ok=True)
        video = Path(row["video"])
        if sha256(video) != row["video_sha256"]:
            raise ValueError("Source video changed: " + row["clip"])
        completed_record = dest / "completed.json"
        if completed_record.exists():
            previous = json.loads(completed_record.read_text())
            current_files = sorted(
                Path(row["annotation_dir"]).glob("sam/shot-*/concept-*.json")
            )
            current_hashes = [
                {"file": str(f.relative_to(row["annotation_dir"])), "sha256": sha256(f)}
                for f in current_files
            ]
            if (
                previous["config_sha256"] != fingerprint
                or previous["source_video_sha256"] != row["video_sha256"]
                or previous["mask_bundle_hashes"] != current_hashes
            ):
                raise ValueError(
                    "Completed controls have stale input provenance: " + row["clip"]
                )
            completed.append(row["clip"])
            continue
        metadata = row["video_metadata"]
        masks, provenance = masks_by_frame(
            Path(row["annotation_dir"]),
            int(metadata["height"]),
            int(metadata["width"]),
            args.height,
            args.width,
        )
        input_record = dest / "input-provenance.json"
        inputs = {
            "video_sha256": row["video_sha256"],
            "mask_bundle_hashes": provenance,
            "config_sha256": fingerprint,
        }
        if input_record.exists():
            if json.loads(input_record.read_text()) != inputs:
                raise ValueError(
                    "Partly cached controls have stale input provenance: " + row["clip"]
                )
        else:
            atomic_json(input_record, inputs)
        total = min(
            row["source_frames"], args.max_source_frames or row["source_frames"]
        )
        starts = window_starts(total, args.frames)
        if not (dest / "prompt.pt").exists():
            save_tensor(
                dest / "prompt.pt",
                {"prompt": text_embedding(row["caption"]), "empty": empty},
            )
        records = []
        iterator = prefetch(
            frames(
                video,
                args.width,
                args.height,
                int(metadata["width"]),
                int(metadata["height"]),
            ),
            args.prefetch,
        )
        writes = BoundedWriter(args.io_workers)
        try:
            for index, image in enumerate(iterator):
                if index >= total:
                    break
                record_file = dest / f"frame-{index:06d}.json"
                if record_file.exists():
                    records.append(json.loads(record_file.read_text()))
                    continue
                normals, depth = estimator.geometry(image)
                objects = masks.get(index, [])
                relit, union = compose_relighting(
                    image, objects, estimator, args.object_batch
                )
                normal = np.full((args.height, args.width, 3), 127, dtype=np.uint8)
                normal[union] = np.clip((normals[union] + 1) * 127.5, 0, 255).astype(
                    np.uint8
                )
                source_objects = np.full(
                    (args.height, args.width, 3), 127, dtype=np.uint8
                )
                source_objects[union] = np.array(image)[union]
                stored_depth = depth.astype(np.float16)
                if not np.isfinite(stored_depth).all():
                    raise ValueError("Depth is outside float16 storage range")
                record = {
                    "source_frame_index": index,
                    "object_tracks": [o["key"] for o in objects],
                    "object_mask_count": len(objects),
                    "union_pixels": int(union.sum()),
                    "depth_low": float(np.min(depth)),
                    "depth_high": float(np.max(depth)),
                }
                writes.submit(
                    save_frame,
                    dest,
                    index,
                    image.copy(),
                    relit.copy(),
                    normal,
                    source_objects,
                    stored_depth,
                    record,
                )
                records.append(record)
                global_frame += 1
                writer.add_scalar("preprocess/frames", global_frame, global_frame)
                writer.add_scalar("preprocess/object_masks", len(objects), global_frame)
                if index == 0:
                    for tag, im in [
                        ("target", image),
                        ("relit_objects", relit),
                        ("object_normals", Image.fromarray(normal)),
                    ]:
                        writer.add_image(
                            "conditions/" + tag,
                            np.array(im),
                            clip_number,
                            dataformats="HWC",
                        )
                if index % 10 == 0:
                    print(
                        json.dumps(
                            {
                                "stage": "controls",
                                "gpu": args.gpu,
                                "clip": row["clip"],
                                "frame": index,
                                "frames": total,
                                "objects": len(objects),
                                "elapsed_seconds": round(time.monotonic() - tick, 1),
                            }
                        ),
                        flush=True,
                    )
        finally:
            try:
                iterator.close()
            finally:
                writes.close()
        if len(records) != total:
            raise ValueError(
                f"Decoded {len(records)} frames; expected {total}: {row['clip']}"
            )
        low = min(r["depth_low"] for r in records)
        high = max(r["depth_high"] for r in records)
        inference = split[row["clip"]] == "validation" or bool(args.max_clips)
        windows = prefetch(
            window_inputs(dest, starts, args.frames, low, high, inference),
            args.prefetch,
            discard=close_window,
        )
        writes = BoundedWriter(args.io_workers)
        try:
            for window in windows:
                start, indices, groups = window
                rgb, relit, normal, depths, source_objects = groups
                path = dest / f"window-{start:06d}.pt"
                try:
                    latent, contexts, inference_controls = encode_window(vae, groups)
                    writes.submit(
                        save_tensor,
                        path,
                        {
                            "target": latent,
                            "inference_controls": inference_controls,
                            "controls": contexts,
                            "clip": row["clip"],
                            "source_id": row["source_id"],
                            "source_frame_indices": indices,
                            "split": split[row["clip"]],
                        },
                    )
                    print(
                        json.dumps(
                            {
                                "stage": "window_save_queued",
                                "gpu": args.gpu,
                                "clip": row["clip"],
                                "start": start,
                            }
                        ),
                        flush=True,
                    )
                finally:
                    close_window(window)
        finally:
            try:
                windows.close()
            finally:
                writes.close()
        atomic_json(
            dest / "completed.json",
            {
                "clip": row["clip"],
                "split": split[row["clip"]],
                "source_video_sha256": row["video_sha256"],
                "mask_bundle_hashes": provenance,
                "total_source_frames": total,
                "window_starts": starts,
                "config_sha256": fingerprint,
                "semantic_verified": False,
                "finished_at": time.time(),
            },
        )
        completed.append(row["clip"])
        writer.add_scalar("preprocess/completed_clips", len(completed), len(completed))
        writer.add_scalar(
            "preprocess/clip_seconds", time.monotonic() - tick, len(completed)
        )
        writer.flush()
        atomic_json(
            args.root / f"preprocess-gpu{args.gpu}-status.json",
            {
                "stage": "preprocessing",
                "completed": len(completed),
                "total": len(chosen),
                "clip": row["clip"],
                "cache": str(cache),
                "updated_at": time.time(),
            },
        )
    atomic_json(
        args.root / f"preprocess-gpu{args.gpu}-status.json",
        {
            "stage": "preprocessing_complete",
            "completed": len(completed),
            "total": len(chosen),
            "cache": str(cache),
            "updated_at": time.time(),
        },
    )
    writer.close()
    print(
        json.dumps(
            {
                "stage": "preprocessing_complete",
                "cache": str(cache),
                "clips": len(completed),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
