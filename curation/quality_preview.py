"""Small temporal review sheets; mask choices are illustrative, not approved labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils
from pipeline import OUT, ROOT, frames_at, record_for


def preview(rel):
    folder = OUT / "clips" / Path(rel).with_suffix("")
    rec = record_for(rel)
    q = json.loads((folder / "qwen.json").read_text())
    kinds = {
        o["sam_prompt"].strip().lower(): o["kind"] for o in q["analysis"]["objects"]
    }
    for audit in q.get("event_reviews", []):
        for obj in audit.get("new_objects", []):
            if isinstance(obj.get("sam_prompt"), str):
                kinds.setdefault(
                    obj["sam_prompt"].strip().lower(), obj.get("kind", "unknown")
                )
    indices = sorted(
        {
            0,
            rec["decoded_frames"] // 4,
            rec["decoded_frames"] // 2,
            3 * rec["decoded_frames"] // 4,
            rec["decoded_frames"] - 1,
        }
    )
    best = {}
    for path in folder.glob("sam/shot-*/concept-*.json"):
        d = json.loads(path.read_text())
        kind = kinds.get(d["prompt"])
        if kind not in ("person", "product", "logo"):
            continue
        for f in d["frames"]:
            i = f["source_frame_index"]
            if i not in indices:
                continue
            for obj in f["objects"]:
                if obj["model_score"] < 0 or not obj["area"]:
                    continue
                key = (i, kind)
                rank = (obj["model_score"], obj["area"])
                if key not in best or rank > best[key][0]:
                    best[key] = (rank, obj, d["prompt"])
    originals = frames_at(ROOT / rel, indices)
    w = 384
    h = round(w * rec["video"]["height"] / rec["video"]["width"])
    label_h = 40
    sheet = Image.new("RGB", (w * len(indices), (h + label_h) * 4), "#171b20")
    draw = ImageDraw.Draw(sheet)
    palette = {
        "person": (255, 130, 40),
        "product": (30, 220, 100),
        "logo": (255, 30, 210),
    }
    for col, i in enumerate(indices):
        for row, kind in enumerate(["original", "person", "product", "logo"]):
            image = originals[i].copy()
            label = f"{kind} | f{i} {rec['frames'][i]['time_seconds']:.2f}s"
            if kind != "original":
                candidate = best.get((i, kind))
                if candidate:
                    _, obj, prompt = candidate
                    mask = mask_utils.decode(
                        {**obj["rle"], "counts": obj["rle"]["counts"].encode("ascii")}
                    ).astype(bool)
                    arr = np.asarray(image).copy()
                    arr[mask] = (
                        arr[mask] * 0.5 + np.array(palette[kind]) * 0.5
                    ).astype(np.uint8)
                    image = Image.fromarray(arr)
                    label += "\n" + prompt[:48]
                else:
                    label += "\nNO VALID MASK"
            x = col * w
            y = row * (h + label_h)
            sheet.paste(image.resize((w, h)), (x, y + label_h))
            draw.text((x + 5, y + 3), label, fill="white")
    output = folder / "qa-temporal-preview.jpg"
    sheet.save(output, quality=90)
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    print(preview(args.path))
