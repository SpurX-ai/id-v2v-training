"""Generate each requested training window once, then read its immutable latent cache."""

from __future__ import annotations
import fcntl
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import Dataset
from .data import (
    atomic_json,
    compose_relighting,
    frames,
    long_edge_size,
    masks_by_frame,
    sha256,
    split_sources,
    window_starts,
)
from .encoding import encode_window
from .normal_assets import normal_assets
from .csv_dataset import load_rows
from .preprocess import close_window, read_window, save_frame, save_tensor


def open_online_cache(root, long_edge=512, length=81, relit_steps=25, object_batch=8):
    root = Path(root)
    long_edge_size(1920, 1080, long_edge)
    if length < 5 or length % 4 != 1 or min(relit_steps, object_batch) < 1:
        raise ValueError(
            "Require 4k+1 frames (at least 5), positive relighting steps and object batch"
        )
    package = Path(__file__).parent
    paths = [p for p in package.glob("*.py") if not p.name.startswith("verify")]
    normal_source, normal_weights = normal_assets()
    config = {
        "mode": "online_windows_v1",
        "long_edge": long_edge,
        "frames": length,
        "relit_steps": relit_steps,
        "object_batch": object_batch,
        "max_source_frames": None,
        "resize": "aspect_preserving_long_edge_short_edge_pad16",
        "depth_normalization": "window_minmax_from_stored_float16",
        "manifest_sha256": sha256(root / "dataset_manifest.json"),
        "sources": json.loads((root / "models/model_sources.json").read_text()),
        "normal_weights_sha256": sha256(normal_weights),
        "normal_code_sha256": {
            str(p.relative_to(normal_source)): sha256(p)
            for folder in ("models", "utils")
            for p in sorted((normal_source / folder).rglob("*.py"))
        },
        "code_sha256": {
            str(p.relative_to(package.parent)): sha256(p) for p in sorted(paths)
        },
    }
    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    cache = root / "cache" / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    # Serialize config publication across DDP ranks/restarted launches.
    with (cache / ".config.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = cache / "config.json"
        if path.exists():
            if json.loads(path.read_text()) != config:
                raise ValueError("Online cache configuration mismatch")
        else:
            atomic_json(path, config)
    return cache, config


class WindowBuilder:
    """GPU work runs in the trainer process on its own local rank, never in a DataLoader worker."""

    def __init__(self, root, config, device):
        from diffusers import AutoencoderKLWan
        from transformers import AutoTokenizer, UMT5EncoderModel
        from .conditioning import ObjectConditions

        models = Path(root) / "models"
        self.config = config
        self.device = device
        self.estimator = ObjectConditions(
            models, relit_steps=config["relit_steps"], device=device
        )
        self.vae = (
            AutoencoderKLWan.from_pretrained(
                models / "wan",
                subfolder="vae",
                torch_dtype=torch.float32,
                local_files_only=True,
            )
            .to(device)
            .eval()
        )
        self.vae.enable_tiling()
        self.tokenizer = AutoTokenizer.from_pretrained(
            models / "wan/tokenizer", local_files_only=True
        )
        # Text embeddings are needed only once per clip. Keep this large model off the GPU between calls.
        self.text_model = UMT5EncoderModel.from_pretrained(
            models / "wan/text_encoder", dtype=torch.bfloat16, local_files_only=True
        ).eval()
        self.empty = self.text_embedding("")

    @torch.inference_mode()
    def text_embedding(self, text):
        self.text_model.to(self.device)
        try:
            tokens = self.tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512,
            ).to(self.device)
            out = self.text_model(**tokens).last_hidden_state
            out[:, int(tokens.attention_mask.sum()) :] = 0
            return out.cpu()
        finally:
            self.text_model.to("cpu")

    def prepare(self, row, start, split, dest):
        length = self.config["frames"]
        meta = row["video_metadata"]
        width, height = long_edge_size(
            int(meta["width"]), int(meta["height"]), self.config["long_edge"]
        )
        indices = list(range(start, start + length))
        missing = [i for i in indices if not (dest / f"frame-{i:06d}.json").exists()]
        if missing:
            masks, _ = masks_by_frame(
                Path(row["annotation_dir"]),
                int(meta["height"]),
                int(meta["width"]),
                height,
                width,
                indices=set(missing),
            )
            # Decode a bounded range. Overlapping frames already committed are reused.
            iterator = frames(
                row["video"],
                width,
                height,
                int(meta["width"]),
                int(meta["height"]),
                start=min(missing),
                count=max(missing) - min(missing) + 1,
            )
            decoded = 0
            try:
                for index, image in enumerate(iterator, min(missing)):
                    decoded += 1
                    try:
                        if index not in missing:
                            continue
                        normals, depth = self.estimator.geometry(image)
                        objects = masks.get(index, [])
                        relit, union = compose_relighting(
                            image, objects, self.estimator, self.config["object_batch"]
                        )
                        try:
                            normal = np.full((height, width, 3), 127, dtype=np.uint8)
                            normal[union] = np.clip(
                                (normals[union] + 1) * 127.5, 0, 255
                            ).astype(np.uint8)
                            original = np.full((height, width, 3), 127, dtype=np.uint8)
                            original[union] = np.array(image)[union]
                            stored = depth.astype(np.float16)
                            if not np.isfinite(stored).all():
                                raise ValueError(
                                    "Depth is outside float16 storage range"
                                )
                            record = {
                                "source_frame_index": index,
                                "object_tracks": [o["key"] for o in objects],
                                "object_mask_count": len(objects),
                                "union_pixels": int(union.sum()),
                                "depth_low": float(stored.min()),
                                "depth_high": float(stored.max()),
                            }
                            save_frame(
                                dest,
                                index,
                                image.copy(),
                                relit.copy(),
                                normal,
                                original,
                                stored,
                                record,
                            )
                        finally:
                            relit.close()
                    finally:
                        image.close()
            finally:
                iterator.close()
            if decoded != max(missing) - min(missing) + 1:
                raise ValueError("Source video ended before the requested window")
        records = [
            json.loads((dest / f"frame-{i:06d}.json").read_text()) for i in indices
        ]
        low = min(r["depth_low"] for r in records)
        high = max(r["depth_high"] for r in records)
        if not (dest / "prompt.pt").exists():
            save_tensor(
                dest / "prompt.pt",
                {"prompt": self.text_embedding(row["caption"]), "empty": self.empty},
            )
        window = read_window(dest, start, length, low, high, split == "validation")
        try:
            latent, controls, inference_controls = encode_window(
                self.vae, window[2], self.device
            )
            return {
                "target": latent,
                "controls": controls,
                "inference_controls": inference_controls,
                "clip": row["clip"],
                "source_id": row["source_id"],
                "source_frame_indices": indices,
                "split": split,
                "pixel_size": [height, width],
                "depth_range": [low, high],
            }
        finally:
            close_window(window)

    def close(self):
        # Used when the first training pass is complete. Later misses recreate the builder lazily.
        del self.estimator, self.vae, self.text_model, self.tokenizer, self.empty
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class OnlineWindows(Dataset):
    def __init__(
        self,
        root,
        cache,
        config,
        *,
        split="train",
        device="cuda:0",
        smoke=False,
        builder_factory=WindowBuilder,
        runtime=None,
    ):
        self.root = Path(root)
        self.cache = Path(cache)
        self.config = config
        self.device = device
        self.builder_factory = builder_factory
        self.runtime = (
            runtime if runtime is not None else {"builder": None, "inputs": {}}
        )
        self.input_records = self.runtime["inputs"]
        self.generated = self.hits = 0
        self.cache_only = False
        rows = load_rows(self.root)
        splits = split_sources(rows)
        chosen = [r for r in rows if splits[r["clip"]] == split]
        if smoke and split == "train" and not chosen:
            chosen = [r for r in rows if splits[r["clip"]] == "validation"]
        self.entries = [
            (r, start, splits[r["clip"]])
            for r in chosen
            for start in window_starts(r["source_frames"], config["frames"])
        ]
        self.paths = [self.path(row, start) for row, start, _ in self.entries]

    @property
    def builder(self):
        return self.runtime["builder"]

    @builder.setter
    def builder(self, value):
        self.runtime["builder"] = value

    def path(self, row, start):
        return self.cache / row["clip"].removesuffix(".mp4") / f"window-{start:06d}.pt"

    def __len__(self):
        return len(self.entries)

    def inputs(self, row):
        # The manifest freezes source files. Verify each clip once in this process, including on cache hits.
        if row["clip"] not in self.input_records:
            if sha256(row["video"]) != row["video_sha256"]:
                raise ValueError("Source video changed: " + row["clip"])
            folder = Path(row["annotation_dir"])
            provenance = [
                {"file": str(p.relative_to(folder)), "sha256": sha256(p)}
                for p in sorted(folder.glob("sam/shot-*/concept-*.json"))
            ]
            if (
                row.get("mask_bundle_hashes") is not None
                and provenance != row["mask_bundle_hashes"]
            ):
                raise ValueError("Frozen annotation hashes changed: " + row["clip"])
            if len(provenance) != row["mask_bundle_count"]:
                raise ValueError("Annotation bundle count changed: " + row["clip"])
            self.input_records[row["clip"]] = {
                "video_sha256": row["video_sha256"],
                "mask_bundle_hashes": provenance,
                "config_sha256": self.cache.name,
            }
        return self.input_records[row["clip"]]

    def require_cached(self, indices=None):
        """Fail before a cache-only epoch rather than recreating expensive controls."""
        missing = []
        for index in range(len(self.paths)) if indices is None else indices:
            path = self.paths[index]
            if not path.is_file() or not (path.parent / "prompt.pt").is_file():
                missing.append(str(path))
        if missing:
            raise FileNotFoundError(
                f"Cache-only epoch has {len(missing)} missing windows/prompts: {missing[:5]}"
            )

    def __getitem__(self, index):
        row, start, split = self.entries[index]
        path = self.paths[index]
        dest = path.parent
        if self.cache_only and (
            not path.is_file() or not (dest / "prompt.pt").is_file()
        ):
            raise FileNotFoundError(
                "Cache-only epoch cannot generate missing inputs: " + str(path)
            )
        dest.mkdir(parents=True, exist_ok=True)
        # A per-clip OS lock protects overlapping windows, shared prompts and DDP padding duplicates.
        with (dest / ".write.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            inputs = self.inputs(row)
            record = dest / "input-provenance.json"
            if record.exists():
                if json.loads(record.read_text()) != inputs:
                    raise ValueError(
                        "Online cache input provenance changed: " + row["clip"]
                    )
            else:
                atomic_json(record, inputs)
            if not path.exists():
                if self.cache_only:
                    raise FileNotFoundError(
                        "Cache-only window disappeared: " + str(path)
                    )
                tick = time.monotonic()
                print(
                    json.dumps(
                        {
                            "stage": "online_cache_build",
                            "clip": row["clip"],
                            "start": start,
                        }
                    ),
                    flush=True,
                )
                if self.builder is None:
                    self.builder = self.builder_factory(
                        self.root, self.config, self.device
                    )
                sample = self.builder.prepare(row, start, split, dest)
                save_tensor(path, sample)
                self.generated += 1
                print(
                    json.dumps(
                        {
                            "stage": "online_cache_saved",
                            "clip": row["clip"],
                            "start": start,
                            "seconds": round(time.monotonic() - tick, 3),
                            "generated": self.generated,
                        }
                    ),
                    flush=True,
                )
            else:
                self.hits += 1
            # Returning the saved payload also ensures the first pass and cache-only passes use identical tensors.
            sample = torch.load(path, map_location="cpu", weights_only=True)
            prompt = torch.load(
                dest / "prompt.pt", map_location="cpu", weights_only=True
            )
        if sample["clip"] != row["clip"] or sample["source_frame_indices"] != list(
            range(start, start + self.config["frames"])
        ):
            raise ValueError("Cached window metadata differs from the requested input")
        return sample, prompt, str(path)

    def release_builder(self):
        if self.builder is not None:
            self.builder.close()
            self.builder = None
