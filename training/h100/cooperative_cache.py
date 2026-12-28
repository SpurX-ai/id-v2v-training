"""Use otherwise-idle input-barrier time for canonical, resumable cache generation.

No model, frame, mask, precision, seed, object batch or denoising setting changes.
Every generated frame calls the original geometry/relighting/save functions.
"""

from contextlib import contextmanager
from collections import OrderedDict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

J = Path(os.environ["IDV2V_RUN_ROOT"])
OUT = J / "cache-prefetch"
ACTIVE_DATASET = None
MANAGER = None


def install_exact_relight_memo(cls, event, max_bytes=256 * 2**20):
    """Reuse only identical crop bytes, prompt and stable seeded track key."""
    from PIL import Image

    if getattr(cls, "_exact_memo_installed", False):
        return
    original = cls.relight

    def relight(self, objects):
        if len(objects) != 1:
            return original(self, objects)
        if not hasattr(self, "_exact_relight_memo"):
            self._exact_relight_memo = OrderedDict()
            self._exact_relight_stats = {"hits": 0, "misses": 0, "bytes": 0}
        image, prompt, track = objects[0]
        key = (
            image.mode,
            image.size,
            prompt,
            track,
            getattr(self, "relit_steps", None),
            getattr(self, "crop_size", None),
            hashlib.sha256(image.tobytes()).digest(),
        )
        cache = self._exact_relight_memo
        stats = self._exact_relight_stats
        if key in cache:
            array = cache.pop(key)
            cache[key] = array
            stats["hits"] += 1
            return [Image.fromarray(array.copy())]
        result = original(self, objects)
        stats["misses"] += 1
        array = np.array(result[0]).copy()
        if array.nbytes <= max_bytes:
            while cache and stats["bytes"] + array.nbytes > max_bytes:
                _, old = cache.popitem(last=False)
                stats["bytes"] -= old.nbytes
            array.setflags(write=False)
            cache[key] = array
            stats["bytes"] += array.nbytes
        if stats["misses"] % 512 == 0:
            event(
                "exact_relight_reuse",
                hits=stats["hits"],
                misses=stats["misses"],
                CPU_cache_bytes=stats["bytes"],
            )
        return result

    cls.relight = relight
    cls._exact_relight_original = original
    cls._exact_memo_installed = True


def pixel_metrics(a, b):
    difference = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mse = float(np.mean(difference.astype(np.float64) ** 2))
    return {
        "identical": bool(np.array_equal(a, b)),
        "max_abs": int(difference.max()),
        "changed_fraction": float(np.mean(difference != 0)),
        "RMSE": float(np.sqrt(mse)),
        "PSNR_dB": float(10 * np.log10(255**2 / mse)) if mse else None,
    }


def native_frame(builder, row, index, prompt_source, directory):
    """Execute original WindowBuilder.prepare, restricted to one real frame.

    Encoding is bypassed only after the diagnostic frame files are committed.
    The unmodified frame-generation method runs with exact-reuse bypassed.
    """
    from PIL import Image
    from training.idv2v import online

    WindowBuilder = online.WindowBuilder
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(prompt_source, directory / "prompt.pt")
    estimator = builder.estimator
    native = getattr(
        type(estimator), "_exact_relight_original", type(estimator).relight
    )
    old_override = estimator.__dict__.get("relight")
    original_config = builder.config
    original_encoder = online.encode_window
    estimator.relight = lambda objects: native(estimator, objects)
    builder.config = {**builder.config, "frames": 1}
    online.encode_window = lambda *args, **kw: (None, [], None)
    prepare = getattr(WindowBuilder.prepare, "__wrapped__", WindowBuilder.prepare)
    try:
        prepare(builder, row, index, "train", directory)
        arrays = {}
        for name in ["rgb", "relit", "normal", "objects"]:
            with Image.open(directory / f"{name}-{index:06d}.png") as im:
                arrays[name] = np.array(im)
        arrays["depth"] = np.load(
            directory / f"depth-{index:06d}.npy", allow_pickle=False
        )
        arrays["record"] = json.loads(
            (directory / f"frame-{index:06d}.json").read_text()
        )
        return arrays
    finally:
        builder.config = original_config
        online.encode_window = original_encoder
        if old_override is None:
            del estimator.relight
        else:
            estimator.relight = old_override


@contextmanager
def preserve_rng(device):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        devices = (
            [torch.device(device).index] if torch.device(device).type == "cuda" else []
        )
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def compute_frame(builder, row, index, image, masks):
    """The arithmetic and call order below match WindowBuilder.prepare verbatim."""
    from training.idv2v.data import compose_relighting

    normals, depth = builder.estimator.geometry(image)
    objects = masks.get(index, [])
    relit, union = compose_relighting(
        image, objects, builder.estimator, builder.config["object_batch"]
    )
    height, width = np.array(image).shape[:2]
    normal = np.full((height, width, 3), 127, dtype=np.uint8)
    normal[union] = np.clip((normals[union] + 1) * 127.5, 0, 255).astype(np.uint8)
    original = np.full((height, width, 3), 127, dtype=np.uint8)
    original[union] = np.array(image)[union]
    stored = depth.astype(np.float16)
    if not np.isfinite(stored).all():
        raise ValueError("Depth is outside float16 storage range")
    record = {
        "source_frame_index": index,
        "object_tracks": [o["key"] for o in objects],
        "object_mask_count": len(objects),
        "union_pixels": int(union.sum()),
        "depth_low": float(stored.min()),
        "depth_high": float(stored.max()),
    }
    return relit, normal, original, stored, record


class Task:
    def __init__(self, dataset, index, claim):
        self.dataset = dataset
        self.index = index
        self.row, self.start, self.split = dataset.entries[index]
        self.path = dataset.paths[index]
        self.dest = self.path.parent
        self.claim = claim
        self.iterator = None
        self.masks = None
        self.decoded_index = None
        self.started = time.monotonic()
        self.frames_done = 0

    def close(self):
        if self.iterator is not None:
            self.iterator.close()
            self.iterator = None
        if self.claim is not None:
            self.claim.close()
            self.claim = None
        self.masks = None

    def step(self, builder):
        from training.idv2v.data import (
            atomic_json,
            frames,
            long_edge_size,
            masks_by_frame,
        )
        from training.idv2v.preprocess import save_frame, save_tensor

        if self.path.exists():
            return "already_complete"
        # The trainer keeps this same per-clip lock for its requested window.
        # We hold it for one frame or encode only, never across a training barrier.
        with (self.dest / ".write.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "busy"
            if self.path.exists():
                return "already_complete"
            inputs = self.dataset.inputs(self.row)
            provenance = self.dest / "input-provenance.json"
            if provenance.exists():
                if json.loads(provenance.read_text()) != inputs:
                    raise ValueError(
                        "Prefetch input provenance changed: " + self.row["clip"]
                    )
            else:
                atomic_json(provenance, inputs)
            length = self.dataset.config["frames"]
            missing = [
                i
                for i in range(self.start, self.start + length)
                if not (self.dest / f"frame-{i:06d}.json").exists()
            ]
            if not missing:
                if self.iterator is not None:
                    self.iterator.close()
                    self.iterator = None
                # Original encoder, 81-frame normalization, prompt and tensor layout.
                sample = builder.prepare(self.row, self.start, self.split, self.dest)
                save_tensor(self.path, sample)
                return "window_saved"
            if self.iterator is None:
                meta = self.row["video_metadata"]
                width, height = long_edge_size(
                    int(meta["width"]),
                    int(meta["height"]),
                    self.dataset.config["long_edge"],
                )
                self.masks, _ = masks_by_frame(
                    Path(self.row["annotation_dir"]),
                    int(meta["height"]),
                    int(meta["width"]),
                    height,
                    width,
                    indices=set(missing),
                )
                self.iterator = frames(
                    self.row["video"],
                    width,
                    height,
                    int(meta["width"]),
                    int(meta["height"]),
                    start=min(missing),
                    count=max(missing) - min(missing) + 1,
                )
                self.decoded_index = min(missing) - 1
            while True:
                try:
                    image = next(self.iterator)
                except StopIteration:
                    self.iterator.close()
                    self.iterator = None
                    # Other windows may have been committed while this task was suspended.
                    if any(
                        not (self.dest / f"frame-{i:06d}.json").exists()
                        for i in range(self.start, self.start + length)
                    ):
                        raise ValueError(
                            "Prefetch decoder ended before the requested frames"
                        )
                    return "frame"
                self.decoded_index += 1
                index = self.decoded_index
                try:
                    if (self.dest / f"frame-{index:06d}.json").exists():
                        continue
                    relit, normal, original, stored, record = compute_frame(
                        builder, self.row, index, image, self.masks
                    )
                    try:
                        save_frame(
                            self.dest,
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
                    self.frames_done += 1
                    return "frame"
                finally:
                    image.close()


class Manager:
    def __init__(self, dataset, place_builder, event):
        self.dataset = dataset
        self.place_builder = place_builder
        self.event = event
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.task = None
        self.order = None
        self.epoch = None
        self.enabled = True
        self.validated = False
        self.all_ranks_validated = False
        self.frames_done = self.windows_done = 0
        self.work_seconds = 0.0
        self.last_report = 0
        self.failure = None
        self.validation_nonce = 0

    def builder(self):
        if self.dataset.builder is None:
            self.dataset.builder = self.dataset.builder_factory(
                self.dataset.root, self.dataset.config, self.dataset.device
            )
        value = self.dataset.builder
        if getattr(value, "_memory_runtime_offloaded", False):
            self.place_builder(value, self.dataset.device)
        return value

    def suspend(self):
        value = self.dataset.builder
        if value is not None and not getattr(value, "_memory_runtime_offloaded", False):
            self.place_builder(value, "cpu")
            torch.cuda.empty_cache()

    def close(self):
        if self.task is not None:
            self.task.close()
            self.task = None

    def report(self, **extra):
        from training.idv2v.data import atomic_json

        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(
            OUT / f"rank-{self.rank}.json",
            {
                "updated_at": time.time(),
                "rank": self.rank,
                "enabled": self.enabled,
                "validated": self.validated,
                "frames_generated": self.frames_done,
                "quality_gate_nonce": self.validation_nonce,
                "windows_generated": self.windows_done,
                "active_seconds": self.work_seconds,
                "failure": self.failure,
                "cache": str(self.dataset.cache),
                "active_clip": self.task.row["clip"] if self.task else None,
                "exact_relight_reuse": getattr(
                    self.dataset.builder.estimator, "_exact_relight_stats", {}
                )
                if self.dataset.builder
                else {},
                **extra,
            },
        )

    def set_order(self, epoch):
        if self.epoch == epoch:
            return
        self.close()
        generator = torch.Generator().manual_seed(42 + epoch - 1)
        self.order = torch.randperm(len(self.dataset), generator=generator).tolist()
        self.epoch = epoch

    def select(self, batch_index, lookahead):
        start = (batch_index + 1) * self.world
        for pos in range(start, min(len(self.order), start + lookahead)):
            index = self.order[pos]
            path = self.dataset.paths[index]
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            claim = (path.parent / f".prefetch-{path.stem}.lock").open("a")
            try:
                fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                claim.close()
                continue
            # Skip a clip which is currently owned by a foreground producer.
            with (path.parent / ".write.lock").open("a") as clip_lock:
                try:
                    fcntl.flock(clip_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    claim.close()
                    continue
            if path.exists():
                claim.close()
                continue
            self.task = Task(self.dataset, index, claim)
            # Existing live-cache monitor discovers this directory from this event.
            self.event(
                "online_cache_build",
                clip=self.task.row["clip"],
                start=self.task.start,
                producer="cooperative_prefetch",
            )
            return True
        return False

    def step(self, epoch, batch_index, lookahead):
        self.set_order(epoch)
        if self.task is None and not self.select(batch_index, lookahead):
            return False
        started = time.monotonic()
        with preserve_rng(self.dataset.device):
            result = self.task.step(self.builder())
        self.work_seconds += time.monotonic() - started
        if result == "frame":
            self.frames_done += 1
            if self.frames_done % 16 == 0:
                self.event(
                    "prefetch_frame_progress",
                    clip=self.task.row["clip"],
                    start=self.task.start,
                    frames_generated=self.frames_done,
                    active_seconds=self.work_seconds,
                )
                self.report()
        elif result in ["window_saved", "already_complete", "busy"]:
            if result == "window_saved":
                self.windows_done += 1
                self.event(
                    "prefetch_window_saved",
                    clip=self.task.row["clip"],
                    start=self.task.start,
                    frames_generated=self.frames_done,
                    windows_generated=self.windows_done,
                    elapsed_seconds=time.monotonic() - self.task.started,
                )
            self.close()
        return result != "busy"

    def validate_reference(self, offset):
        """Compare actual canonical cached pixels/depth; rank 0 also re-encodes a window."""
        from PIL import Image
        from training.idv2v.data import (
            frames,
            long_edge_size,
            masks_by_frame,
            atomic_json,
        )

        self.set_order(1)
        position = self.rank + max(0, min(offset - 1, 3)) * self.world
        index = self.order[position]
        row, start, split = self.dataset.entries[index]
        dest = self.dataset.paths[index].parent
        self.dataset.inputs(row)
        meta = row["video_metadata"]
        width, height = long_edge_size(
            int(meta["width"]), int(meta["height"]), self.dataset.config["long_edge"]
        )
        frame_index = start + 40
        result = {
            "rank": self.rank,
            "clip": row["clip"],
            "frame": frame_index,
            "cache": str(self.dataset.cache),
        }
        with preserve_rng(self.dataset.device):
            builder = self.builder()
            # Distinguish changes introduced by this implementation from
            # CUDA replay variation in a previously stored diffusion result.
            workdir = OUT / "quality-work"
            workdir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=f"rank-{self.rank}-", dir=workdir
            ) as tmp:
                native_warmup = native_frame(
                    builder, row, frame_index, dest / "prompt.pt", Path(tmp) / "warmup"
                )
                native_reference = native_frame(
                    builder,
                    row,
                    frame_index,
                    dest / "prompt.pt",
                    Path(tmp) / "reference",
                )
            memo = getattr(builder.estimator, "_exact_relight_memo", None)
            if memo is not None:
                memo.clear()
                builder.estimator._exact_relight_stats["bytes"] = 0
            masks, _ = masks_by_frame(
                Path(row["annotation_dir"]),
                int(meta["height"]),
                int(meta["width"]),
                height,
                width,
                indices={frame_index},
            )
            iterator = frames(
                row["video"],
                width,
                height,
                int(meta["width"]),
                int(meta["height"]),
                start=frame_index,
                count=1,
            )
            image = next(iterator)
            try:
                relit, normal, objects, depth, record = compute_frame(
                    builder, row, frame_index, image, masks
                )
                expected = json.loads(
                    (dest / f"frame-{frame_index:06d}.json").read_text()
                )
                checks = {"record": record == expected}
                for name, array in [
                    ("rgb", np.array(image)),
                    ("relit", np.array(relit)),
                    ("normal", normal),
                    ("objects", objects),
                ]:
                    with Image.open(dest / f"{name}-{frame_index:06d}.png") as ref:
                        checks[name] = np.array_equal(array, np.array(ref))
                checks["depth"] = np.array_equal(
                    depth,
                    np.load(dest / f"depth-{frame_index:06d}.npy", allow_pickle=False),
                )
                candidate = {
                    "rgb": np.array(image),
                    "relit": np.array(relit),
                    "normal": normal,
                    "objects": objects,
                    "depth": depth,
                    "record": record,
                }
                native_checks = {
                    k: (
                        candidate[k] == native_reference[k]
                        if k == "record"
                        else np.array_equal(candidate[k], native_reference[k])
                    )
                    for k in candidate
                }
                native_repeat = pixel_metrics(
                    native_warmup["relit"], native_reference["relit"]
                )
                candidate_error = pixel_metrics(
                    candidate["relit"], native_reference["relit"]
                )
                with Image.open(dest / f"relit-{frame_index:06d}.png") as stored:
                    replay_error = pixel_metrics(candidate["relit"], np.array(stored))
                result["native_repeat_metrics"] = native_repeat
                result["candidate_vs_native_metrics"] = candidate_error
                result["candidate_vs_stored_replay_metrics"] = replay_error
                result["original_prepare_checks"] = native_checks
                # A one-level 8-bit variation is accepted only if it is no
                # larger than variation measured between two native replays.
                native_envelope = (
                    not native_repeat["identical"]
                    and candidate_error["max_abs"] <= 1
                    and candidate_error["RMSE"] <= native_repeat["RMSE"] * 1.05 + 1e-8
                    and candidate_error["changed_fraction"] <= 0.01
                )
                result["within_measured_native_replay_variation"] = native_envelope
                for label, array in [
                    ("candidate", candidate["relit"]),
                    ("native", native_reference["relit"]),
                ]:
                    Image.fromarray(array).save(
                        OUT / f"quality-{label}-rank-{self.rank}.png"
                    )
                relit.close()
                result["object_masks"] = record["object_mask_count"]
                result["frame_bitwise_checks"] = checks
                if self.rank == 0:
                    sample = builder.prepare(row, start, split, dest)
                    original = torch.load(
                        self.dataset.paths[index], map_location="cpu", weights_only=True
                    )
                    checks_latent = {
                        "target": torch.equal(sample["target"], original["target"])
                    }
                    checks_latent.update(
                        {
                            f"control_{i}": torch.equal(v, original["controls"][i])
                            for i, v in enumerate(sample["controls"])
                        }
                    )
                    self.suspend()
                    prompt = torch.load(
                        dest / "prompt.pt", map_location="cpu", weights_only=True
                    )
                    checks_latent["prompt"] = torch.equal(
                        builder.text_embedding(row["caption"]), prompt["prompt"]
                    )
                    checks_latent["empty_prompt"] = torch.equal(
                        builder.empty, prompt["empty"]
                    )
                    result["latent_bitwise_checks"] = checks_latent
                stable_planes = all(v for k, v in checks.items() if k != "relit")
                stable_native = all(v for k, v in native_checks.items() if k != "relit")
                result["passed"] = (
                    stable_planes
                    and stable_native
                    and (native_checks["relit"] or native_envelope)
                    and all(result.get("latent_bitwise_checks", {}).values())
                )
            finally:
                image.close()
                iterator.close()
                self.suspend()
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(OUT / f"quality-rank-{self.rank}.json", result)
        self.event(
            "prefetch_quality_checked",
            **{k: v for k, v in result.items() if k != "rank"},
        )
        return result["passed"]


def register_dataset(dataset):
    global ACTIVE_DATASET
    if dataset.entries and dataset.entries[0][2] == "train":
        ACTIVE_DATASET = dataset


def bootstrap(dataset, offset, group, place_builder, event):
    global MANAGER
    MANAGER = Manager(dataset, place_builder, event)
    passed = False
    try:
        passed = MANAGER.validate_reference(offset)
    except Exception as exc:
        MANAGER.failure = repr(exc)
        MANAGER.suspend()
        event("prefetch_quality_error", error=repr(exc))
        from training.idv2v.data import atomic_json

        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(
            OUT / f"quality-rank-{MANAGER.rank}.json",
            {"rank": MANAGER.rank, "passed": False, "error": repr(exc)},
        )
    flag = torch.tensor(int(passed), dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    MANAGER.validated = bool(flag.item())
    MANAGER.all_ranks_validated = MANAGER.validated
    MANAGER.enabled = MANAGER.validated
    MANAGER.validation_nonce = 1
    MANAGER.report()
    event("prefetch_quality_gate", enabled=MANAGER.enabled)


def input_barrier(group, timeout, place_builder, event, **details):
    """All ranks execute the same two CPU collectives, even if prefetch is disabled."""
    ready = torch.ones(1, dtype=torch.int32)
    work = dist.all_reduce(ready, group=group, async_op=True)
    started = time.monotonic()
    control_path = J / "cache-prefetch-control.json"
    controls = json.loads(control_path.read_text()) if control_path.exists() else {}

    def maybe_revalidate():
        if MANAGER is None:
            return
        nonce = controls.get("quality_gate_nonce", 0)
        if nonce <= getattr(MANAGER, "validation_nonce", 0):
            return
        MANAGER.validation_nonce = nonce
        MANAGER.close()
        try:
            MANAGER.validated = MANAGER.validate_reference(details["batch_index"])
            MANAGER.failure = None
        except Exception as exc:
            MANAGER.validated = False
            MANAGER.failure = repr(exc)
            MANAGER.suspend()
            event("prefetch_quality_error", error=repr(exc))
        MANAGER.report()

    def can_work():
        return (
            MANAGER is not None
            and getattr(MANAGER, "validated", True)
            and getattr(MANAGER, "all_ranks_validated", True)
            and controls.get("enabled", True)
            and details.get("epoch") == 1
        )

    maybe_revalidate()
    enabled = can_work()
    next_control_check = time.monotonic() + 2
    while not work.is_completed():
        if time.monotonic() >= next_control_check:
            controls = (
                json.loads(control_path.read_text()) if control_path.exists() else {}
            )
            maybe_revalidate()
            enabled = can_work()
            next_control_check = time.monotonic() + 2
        if enabled:
            try:
                did_work = MANAGER.step(
                    details["epoch"],
                    details["batch_index"],
                    controls.get("lookahead_windows", 512),
                )
            except torch.OutOfMemoryError as exc:
                MANAGER.enabled = False
                MANAGER.validated = False
                MANAGER.all_ranks_validated = False
                MANAGER.failure = "prefetch CUDA OOM: " + str(exc)
                MANAGER.close()
                MANAGER.suspend()
                MANAGER.report()
                event("prefetch_disabled", reason=MANAGER.failure)
                enabled = False
                did_work = False
            if not did_work:
                time.sleep(0.02)
        else:
            time.sleep(0.02)
    work.wait()
    maybe_revalidate()
    if MANAGER is not None:
        MANAGER.suspend()
        MANAGER.report(last_barrier_seconds=time.monotonic() - started, **details)
    # Another rank may be finishing its last atomic frame/VAE encode. Never
    # enqueue GPU collectives until every producer has offloaded its models.
    dist.monitored_barrier(group=group, timeout=timeout, wait_all_ranks=True)
    valid = torch.tensor(int(getattr(MANAGER, "validated", False)), dtype=torch.int32)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
    if MANAGER is not None:
        MANAGER.all_ranks_validated = bool(valid.item())
        MANAGER.enabled = MANAGER.all_ranks_validated and controls.get("enabled", True)
    if ready.item() != dist.get_world_size(group):
        raise RuntimeError("Unexpected CPU input-readiness reduction")


def close_for_dataset(dataset):
    if MANAGER is not None and MANAGER.dataset is dataset:
        MANAGER.close()
