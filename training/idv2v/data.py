"""Align source frames, all object masks, and fixed-length training windows."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def window_starts(total, length=81):
    if total < length:
        raise ValueError("Source clip is shorter than the requested real-frame window")
    starts = list(range(0, total - length + 1, length - 1))
    if starts[-1] != total - length:
        starts.append(total - length)
    return starts


def resize_plan(source_width, source_height, width, height):
    ratio = min(width / source_width, height / source_height)
    nw, nh = max(1, round(source_width * ratio)), max(1, round(source_height * ratio))
    return nw, nh, (width - nw) // 2, (height - nh) // 2


def long_edge_size(source_width, source_height, long_edge=512):
    """Preserve aspect ratio; pad only the short edge to Wan's 16-pixel grid."""
    if min(source_width, source_height) <= 0 or long_edge < 16 or long_edge % 16:
        raise ValueError(
            "Positive source dimensions and a long edge divisible by 16 are required"
        )
    scale = long_edge / max(source_width, source_height)
    width = max(1, round(source_width * scale))
    height = max(1, round(source_height * scale))
    return ((width + 15) // 16 * 16, (height + 15) // 16 * 16)


def frames(video, width, height, source_width, source_height, *, start=0, count=None):
    # Keep frame indices unchanged; audio is not used for video diffusion training.
    if start < 0 or (count is not None and count < 1):
        raise ValueError("Invalid source frame range")
    nw, nh, left, top = resize_plan(source_width, source_height, width, height)
    vf = f"scale={nw}:{nh},pad={width}:{height}:{left}:{top}:color=gray"
    if start or count is not None:
        end = start + count - 1 if count is not None else 2147483647
        vf = f"select=between(n\\,{start}\\,{end})," + vf
    limit = ["-frames:v", str(count)] if count is not None else []
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
        ]
        + limit
        + ["pipe:1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    size = width * height * 3
    try:
        while True:
            chunks = []
            remaining = size
            while remaining:
                chunk = process.stdout.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            if not chunks:
                break
            if remaining:
                raise ValueError("Partial decoded video frame")
            yield Image.fromarray(
                np.frombuffer(b"".join(chunks), np.uint8).reshape(height, width, 3)
            )
        error = process.stderr.read().decode(errors="replace")
        if process.wait():
            raise RuntimeError("FFmpeg decode failed: " + error[:1000])
    finally:
        if process.poll() is None:
            process.terminate()
        process.stdout.close()
        process.stderr.close()
        process.wait()


def masks_by_frame(
    folder, source_height, source_width, target_height, target_width, *, indices=None
):
    result = {}
    files = sorted(Path(folder).glob("sam/shot-*/concept-*.json"))
    provenance = []
    nw, nh, left, top = resize_plan(
        source_width, source_height, target_width, target_height
    )
    ratio = min(target_width / source_width, target_height / source_height)
    for file in files:
        data = json.loads(file.read_text())
        provenance.append(
            {"file": str(file.relative_to(folder)), "sha256": sha256(file)}
        )
        for row in data.get("frames", []):
            index = row["source_frame_index"]
            if indices is not None and index not in indices:
                continue
            for obj in row.get("objects", []):
                if obj.get("area", 0) <= 0 or obj.get("removed", False):
                    continue
                rle = obj["rle"].copy()
                if rle["size"] != [source_height, source_width]:
                    raise ValueError(f"Mask/source dimensions mismatch: {file}")
                if isinstance(rle["counts"], str):
                    rle["counts"] = rle["counts"].encode("ascii")
                mask = mask_utils.decode(rle).astype(np.uint8)
                if int(mask.sum()) != int(obj["area"]):
                    raise ValueError(f"Mask area mismatch: {file}")
                scaled = np.array(
                    Image.fromarray(mask).resize((nw, nh), Image.Resampling.NEAREST)
                ).astype(bool)
                canvas = np.zeros((target_height, target_width), bool)
                canvas[top : top + nh, left : left + nw] = scaled
                if not canvas.any():
                    ys, xs = np.nonzero(mask)
                    px = min(target_width - 1, left + round(float(xs.mean()) * ratio))
                    py = min(target_height - 1, top + round(float(ys.mean()) * ratio))
                    canvas[py, px] = True
                key = str(file.relative_to(folder)) + ":" + str(obj["track_id"])
                result.setdefault(index, []).append(
                    {
                        "key": key,
                        "prompt": data["prompt"],
                        "mask": canvas,
                        "score": obj.get("model_score"),
                        "area": obj["area"],
                    }
                )
    return result, provenance


def compose_relighting(image, objects, estimator, batch_size=8):
    rgb = np.array(image)
    total = np.zeros_like(rgb, dtype=np.float32)
    counts = np.zeros(rgb.shape[:2], dtype=np.float32)
    crops = []
    placements = []
    for obj in objects:
        mask = obj["mask"]
        ys, xs = np.nonzero(mask)
        pad = max(8, round(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.1))
        x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        x1, y1 = (
            min(image.width, int(xs.max()) + pad + 1),
            min(image.height, int(ys.max()) + pad + 1),
        )
        local = mask[y0:y1, x0:x1]
        crop = rgb[y0:y1, x0:x1].copy()
        crop[~local] = 127
        crops.append((Image.fromarray(crop), obj["prompt"], obj["key"]))
        placements.append((x0, y0, x1, y1, local))
    for start in range(0, len(crops), batch_size):
        outputs = estimator.relight(crops[start : start + batch_size])
        for output, (x0, y0, x1, y1, local) in zip(
            outputs, placements[start : start + batch_size]
        ):
            out = np.array(output).astype(np.float32)
            total[y0:y1, x0:x1] += out * local[:, :, None]
            counts[y0:y1, x0:x1] += local
    union = counts > 0
    result = np.full_like(rgb, 127)
    result[union] = np.clip(total[union] / counts[union, None], 0, 255).astype(np.uint8)
    return Image.fromarray(result), union


def split_sources(rows):
    sources = sorted(
        {r["source_id"] for r in rows},
        key=lambda x: hashlib.sha256(("idv2v-42-" + x).encode()).digest(),
    )
    n = max(1, round(len(sources) * 0.1))
    val = set(sources[:n])
    return {
        r["clip"]: ("validation" if r["source_id"] in val else "train") for r in rows
    }
