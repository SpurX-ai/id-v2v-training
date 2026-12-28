"""이관 → 7~15초 분할 → 기존 Qwen/SAM → manifest → 가변 GPU 학습.

기본 실행은 계획만 출력합니다. 실제 작업은 --execute로 시작하며 root는 전용 새
데이터 디렉터리여야 합니다. 현재 실행 중인 릴리스/데이터는 수정하지 않습니다.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mpeg", ".mpg"}
PROJECT = Path(__file__).resolve().parents[2]
CURATION_MODULES = (
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "sam3",
    "numpy",
    "PIL",
    "pycocotools",
    "cv2",
    "av",
    "torchcodec",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def gpu_selection(count, ids=None, environ=None):
    if count < 1:
        raise ValueError("--gpus must be positive")
    env = os.environ if environ is None else environ
    available = (
        ids.split(",")
        if ids is not None
        else env.get("CUDA_VISIBLE_DEVICES", "").split(",")
    )
    available = [x.strip() for x in available if x.strip()]
    if not available:
        available = list(map(str, range(count)))
    if len(available) < count or len(set(available)) != len(available):
        raise ValueError("GPU ids must be distinct and supply at least --gpus devices")
    if ids is not None and len(available) != count:
        raise ValueError("--gpu-ids count must equal --gpus")
    return available[:count]


def segment_ranges(duration, cuts=(), minimum=7.0, maximum=15.0):
    """Prefer a nearby scene cut while keeping all output lengths in range.

    A short final tail overlaps the previous clip; videos shorter than minimum are
    excluded, never padded, looped, or concatenated across unrelated sources.
    """
    if not math.isfinite(duration) or duration <= 0 or not 0 < minimum <= maximum:
        raise ValueError("Invalid duration/clip bounds")
    if duration < minimum:
        return []
    points = sorted({float(t) for t in cuts if 0 < float(t) < duration})
    start = 0.0
    result = []
    while duration - start > maximum:
        options = [
            t
            for t in points
            if start + minimum <= t <= start + maximum and duration - t >= minimum
        ]
        end = (
            min(options, key=lambda t: abs(t - (start + maximum)))
            if options
            else start + maximum
        )
        result.append((start, end))
        start = end
    if duration - start < minimum:
        start = duration - minimum
    result.append((start, duration))
    return result


def probe(path):
    result = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames,duration:format=duration",
                "-of",
                "json",
                str(path),
            ],
            timeout=60,
        )
    )
    stream = result["streams"][0]
    duration = float(stream.get("duration") or result["format"]["duration"])
    return stream, duration


def scene_cuts(path):
    run = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-threads",
            "1",
            "-i",
            str(path),
            "-an",
            "-sn",
            "-vf",
            "scale=256:-2,select=gt(scene\\,0.12),showinfo",
            "-filter_threads",
            "1",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=3600,
        check=True,
    )
    return [float(t) for t in re.findall(r"pts_time:([0-9.eE+-]+)", run.stderr)]


def source_group(source, name, content_hash):
    # OpenVid's YouTube id is 11 characters; different excerpts stay in one split.
    if source.get("family") == "openvid":
        match = re.match(r"([A-Za-z0-9_-]{11})_", Path(name).stem)
        if match:
            return "Youtube:" + match[1]
    return source.get("group") or "sha256:" + content_hash


def source_entries(source):
    path = Path(source["path"])
    if not path.exists():
        raise FileNotFoundError(path)
    if source["kind"] == "manifest":
        for row in json.loads(path.read_text()):
            video = (path.parent / row["file"]).resolve()
            yield str(video), video, None, row.get("key")
    elif source["kind"] == "archives":
        for archive in sorted(path.glob("*.zip")):
            # Fail explicitly on incomplete archives instead of silently losing data.
            with zipfile.ZipFile(archive) as z:
                for item in z.infolist():
                    if (
                        not item.is_dir()
                        and Path(item.filename).suffix.lower() in VIDEO_EXTENSIONS
                    ):
                        yield (
                            str(archive) + "!" + item.filename,
                            archive,
                            item,
                            row_group(source, item.filename),
                        )
    elif source["kind"] == "directory":
        for video in sorted(path.rglob("*")):
            if video.is_file() and video.suffix.lower() in VIDEO_EXTENSIONS:
                yield str(video), video, None, row_group(source, video.name)
    else:
        raise ValueError("Unknown source kind: " + source["kind"])


def row_group(source, name):
    if source.get("family") == "openvid":
        match = re.match(r"([A-Za-z0-9_-]{11})_", Path(name).stem)
        if match:
            return "Youtube:" + match[1]
    return None


def inventory(config):
    report = {
        "sources": [],
        "backup_masks": [],
        "notice": "File/archive entries are not content-deduplicated. Derived data is counted separately.",
    }
    for source in config["sources"]:
        count = 0
        errors = []
        try:
            for _ in source_entries(source):
                count += 1
        except (OSError, zipfile.BadZipFile, ValueError) as exc:
            errors.append(str(exc))
        report["sources"].append({**source, "video_entries": count, "errors": errors})
    for path in config.get("backup_masks", []):
        root = Path(path)
        report["backup_masks"].append(
            {
                "root": str(root),
                "mask_videos": sum(1 for _ in (root / "mask_videos").glob("*.mp4")),
                "frame_masks_present": (root / "frame_masks").is_dir(),
                "format": "selected foreground; not all-object SAM RLE",
            }
        )
    return report


def database(root):
    db = sqlite3.connect(root / "migration.sqlite")
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE IF NOT EXISTS sources(locator TEXT PRIMARY KEY, signature TEXT, sha TEXT, video TEXT, source_id TEXT)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS source_sha ON sources(sha)")
    db.execute("CREATE TABLE IF NOT EXISTS prepared(sha TEXT PRIMARY KEY, result TEXT)")
    return db


def transfer(stream, root, suffix):
    temp = root / f".transfer-{os.getpid()}"
    h = hashlib.sha256()
    with temp.open("wb") as out:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            out.write(chunk)
            h.update(chunk)
    sha = h.hexdigest()
    dest = root / "sources" / sha[:2] / (sha + suffix.lower())
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if digest(dest) != sha:
            raise ValueError("Existing migrated source is corrupt: " + str(dest))
        temp.unlink()
    else:
        temp.replace(dest)
    return sha, dest


def migrate(root, config, db):
    # Keep each ZIP open: reparsing a 15k-entry central directory per video would
    # turn large HD migrations into quadratic work.
    with ExitStack() as resources:
        _migrate(root, config, db, resources)


def _migrate(root, config, db, resources):
    archives = {}
    count = 0
    for source in config["sources"]:
        for locator, path, item, group in source_entries(source):
            stat = path.stat()
            signature = json.dumps(
                [stat.st_size, stat.st_mtime_ns, item.CRC if item else None]
            )
            prior = db.execute(
                "SELECT * FROM sources WHERE locator=?", (locator,)
            ).fetchone()
            if (
                prior
                and prior["signature"] == signature
                and Path(prior["video"]).is_file()
            ):
                continue
            if prior:
                raise ValueError(
                    "Source changed after migration; use a new root: " + locator
                )
            if item:
                if path not in archives:
                    archives[path] = resources.enter_context(zipfile.ZipFile(path))
                with archives[path].open(item) as stream:
                    sha, dest = transfer(stream, root, Path(item.filename).suffix)
            else:
                with path.open("rb") as stream:
                    sha, dest = transfer(stream, root, path.suffix)
            group = group or source_group(source, locator, sha)
            # Identical bytes always share the same split group.
            same = db.execute(
                "SELECT source_id FROM sources WHERE sha=? LIMIT 1", (sha,)
            ).fetchone()
            if same:
                group = same["source_id"]
            db.execute(
                "INSERT INTO sources VALUES(?,?,?,?,?)",
                (locator, signature, sha, str(dest), group),
            )
            db.commit()
            count += 1
            if count % 1000 == 0:
                print(
                    json.dumps({"stage": "migration", "new_entries": count}), flush=True
                )
    # Preserve historical masks/metadata without pretending they are all-object labels.
    for index, path in enumerate(config.get("backup_masks", [])):
        source = Path(path)
        target = root / "legacy_masks" / str(index)
        target.mkdir(parents=True, exist_ok=True)
        for folder in ("mask_videos", "mask_metadata", "masks"):
            if (source / folder).is_dir():
                subprocess.run(
                    [
                        "rsync",
                        "-a",
                        "--partial",
                        str(source / folder) + "/",
                        str(target / folder) + "/",
                    ],
                    check=True,
                )
        target.mkdir(parents=True, exist_ok=True)
        for csv in source.glob("*.csv"):
            shutil.copy2(csv, target / csv.name)


def prepare(root, config, db):
    minimum = config.get("min_seconds", 7.0)
    maximum = config.get("max_seconds", 15.0)
    for row in db.execute("SELECT * FROM sources GROUP BY sha ORDER BY sha").fetchall():
        prior = db.execute(
            "SELECT result FROM prepared WHERE sha=?", (row["sha"],)
        ).fetchone()
        if prior:
            result = json.loads(prior[0])
            if all((root / "clips" / r["clip"]).is_file() for r in result["clips"]):
                continue
            raise FileNotFoundError("Previously prepared clip disappeared")
        video = Path(row["video"])
        if digest(video) != row["sha"]:
            raise ValueError("Migrated source changed: " + str(video))
        _, duration = probe(video)
        ranges = segment_ranges(
            duration, scene_cuts(video) if duration > maximum else (), minimum, maximum
        )
        records = []
        for index, (start, end) in enumerate(ranges):
            rel = f"{row['sha']}/{index:04d}.mp4"
            dest = root / "clips" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.stem + ".partial.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-threads",
                    "2",
                    "-i",
                    str(video),
                    "-ss",
                    str(start),
                    "-t",
                    str(end - start),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-sn",
                    "-vf",
                    f"scale=w='min({config.get('long_edge', 512)},iw)':h='min({config.get('long_edge', 512)},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "18",
                    "-preset",
                    "medium",
                    "-fps_mode",
                    "passthrough",
                    "-threads",
                    "2",
                    "-y",
                    str(temp),
                ],
                check=True,
                timeout=3600,
            )
            _, actual_duration = probe(temp)
            if not minimum - 0.1 <= actual_duration <= maximum + 0.1:
                raise ValueError("Encoded clip duration outside required range")
            temp.replace(dest)
            records.append(
                {
                    "clip": rel,
                    "source_id": row["source_id"],
                    "source_sha256": row["sha"],
                    "source_start_seconds": start,
                    "source_end_seconds": end,
                    "sha256": digest(dest),
                }
            )
        result = {
            "clips": records,
            "excluded_reason": None if ranges else "shorter_than_min_seconds",
        }
        db.execute("INSERT INTO prepared VALUES(?,?)", (row["sha"], json.dumps(result)))
        db.commit()


def prepared_records(db):
    return [
        r
        for row in db.execute("SELECT result FROM prepared ORDER BY sha")
        for r in json.loads(row[0])["clips"]
    ]


def snapshot_curation(root, config):
    source = Path(config["curation_code"])
    dest = root / "curation_code"
    files = sorted(p.name for p in source.glob("*.py"))
    hashes = {name: digest(source / name) for name in files}
    lock = dest / "source_hashes.json"
    if lock.exists():
        prior = json.loads(lock.read_text())
        if set(prior) - set(hashes) or any(
            hashes.get(name) != h
            or not (dest / name).is_file()
            or digest(dest / name) != h
            for name, h in prior.items()
        ):
            raise ValueError("Curation implementation changed; use a new root")
        missing = set(hashes) - set(prior)
        # Repair the old five-file snapshot by adding its omitted dependency only.
        # Existing source and snapshot files must remain byte-for-byte unchanged.
        if missing and missing != {"sam_conditioning_recovery.py"}:
            raise ValueError("Curation implementation changed; use a new root")
        for name in missing:
            if (dest / name).exists() and digest(dest / name) != hashes[name]:
                raise ValueError("Curation dependency changed; use a new root")
            if not (dest / name).exists():
                shutil.copy2(source / name, dest / name)
        if missing:
            atomic(lock, hashes)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copy2(source / name, dest / name)
        atomic(lock, hashes)
    return dest


def load_curation(root, config, worker):
    code = snapshot_curation(root, config)
    sys.path.insert(0, str(code))
    import pipeline
    import preflight

    pipeline.ROOT = preflight.ROOT = root / "clips"
    pipeline.OUT = preflight.OUT = root / "annotations"
    pipeline.RUNTIME = Path(config["curation_runtime"])
    pipeline.GPU_STATUS = pipeline.OUT / f"gpu-{worker}-status.json"
    return pipeline, preflight


def annotation_worker(root, config, worker, workers):
    pipeline, preflight = load_curation(root, config, worker)
    with database(root) as db:
        records = prepared_records(db)[worker::workers]
    paths = []
    import torch

    def inspected_paths():
        for row in records:
            record = preflight.inspect(root / "clips" / row["clip"])
            if record["status"] != "scanned":
                raise ValueError("Preflight failed for " + row["clip"])
            if config.get("curation_only"):
                if record["sha256"] != row["sha256"]:
                    raise ValueError("Prepared clip hash differs: " + row["clip"])
                if max(int(record["video"][key]) for key in ("width", "height")) > 512:
                    raise ValueError("Prepared clip exceeds 512: " + row["clip"])
            paths.append(row["clip"])
            yield row["clip"]

    for stage in ("qwen", "sam"):
        model = None
        keyword = {}
        try:
            # Validate each clip immediately before Qwen, rather than scanning
            # the entire shard before any GPU work. Reuse one model per stage.
            candidates = inspected_paths() if stage == "qwen" else paths
            for index, rel in enumerate(candidates, 1):
                folder = root / "annotations/clips" / Path(rel).with_suffix("")
                target = folder / (
                    "qwen.json" if stage == "qwen" else "sam-status.json"
                )
                old = json.loads(target.read_text()) if target.exists() else {}
                if old.get("status") in (
                    ["completed"] if stage == "qwen" else ["completed", "skipped"]
                ):
                    continue
                if stage == "sam":
                    from qwen_semantics import confirmed_empty_targets
                    from semantic_cache import bind_status

                    qwen = json.loads((folder / "qwen.json").read_text())
                    if not qwen["analysis"].get(
                        "dynamic_relevant"
                    ) or confirmed_empty_targets(qwen, pipeline.record_for(rel)):
                        atomic(
                            target,
                            bind_status(
                                {
                                    "status": "skipped",
                                    "reason": "Non-dynamic clip or reviewed empty target inventory",
                                    "training_eligible": False,
                                },
                                qwen,
                            ),
                        )
                        continue
                if model is None:
                    print(
                        json.dumps(
                            {
                                "worker": worker,
                                "stage": stage,
                                "status": "loading_model",
                                "clip": rel,
                            }
                        ),
                        flush=True,
                    )
                    model = (
                        pipeline.load_qwen_engine()
                        if stage == "qwen"
                        else pipeline.make_sam_predictor()
                    )
                    keyword = (
                        {"engine": model} if stage == "qwen" else {"predictor": model}
                    )
                print(
                    json.dumps(
                        {
                            "worker": worker,
                            "stage": stage,
                            "status": "processing",
                            "clip": rel,
                            "index": index,
                            "total": len(records),
                        }
                    ),
                    flush=True,
                )
                getattr(pipeline, stage + "_stage")([rel], **keyword)
                if stage == "sam":
                    atomic(target, bind_status(json.loads(target.read_text()), qwen))
        finally:
            del keyword, model
            gc.collect()
            torch.cuda.empty_cache()
    import quality

    for rel in paths:
        report = quality.quality_clip(rel)
        if report["structural_status"] != "passed":
            raise ValueError("Structural annotation QA failed: " + rel)


def annotate(root, config, gpus):
    snapshot_curation(root, config)
    children = []
    try:
        for index, gpu in enumerate(gpus):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["CURATION_RESUME_RESPONSES"] = "1"
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "training.idv2v.pipeline",
                        "--config",
                        str(root / "pipeline-config.json"),
                        "--root",
                        str(root),
                        "--worker",
                        str(index),
                        "--workers",
                        str(len(gpus)),
                    ],
                    env=env,
                    cwd=PROJECT,
                )
            )
        while children:
            for child in children[:]:
                code = child.poll()
                if code is not None:
                    children.remove(child)
                    if code:
                        raise RuntimeError(f"Annotation worker exited with {code}")
            if children:
                time.sleep(2)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def freeze(root, config, db):
    rows = []
    excluded = []
    seen = set()
    for row in prepared_records(db):
        rel = row["clip"]
        video = root / "clips" / rel
        folder = root / "annotations/clips" / Path(rel).with_suffix("")
        status = json.loads((folder / "sam-status.json").read_text())
        if status["status"] == "skipped":
            excluded.append({"clip": rel, "reason": status.get("reason")})
            continue
        q = json.loads((folder / "qwen.json").read_text())
        qc = json.loads((folder / "qc.json").read_text())
        pre = json.loads(
            (
                root / "annotations/preflight" / Path(rel).with_suffix(".json")
            ).read_text()
        )
        bundles = sorted(folder.glob("sam/shot-*/concept-*.json"))
        sha = digest(video)
        if (
            status["status"] != "completed"
            or q.get("status") != "completed"
            or qc["structural_status"] != "passed"
            or not bundles
        ):
            raise ValueError("Missing completed annotations: " + rel)
        if any(
            sha != expected
            for expected in (
                row["sha256"],
                q["source_sha256"],
                status["source_sha256"],
                pre["sha256"],
                qc["source_sha256"],
            )
        ):
            raise ValueError("Annotation/video provenance differs: " + rel)
        if (
            config.get("curation_only")
            and max(int(pre["video"][key]) for key in ("width", "height")) > 512
        ):
            raise ValueError("Prepared clip exceeds 512: " + rel)
        if pre["decoded_frames"] < config.get("frames", 81):
            excluded.append({"clip": rel, "reason": "insufficient_real_frames"})
            continue
        if sha in seen:
            excluded.append({"clip": rel, "reason": "duplicate_clip_sha256"})
            continue
        seen.add(sha)
        rows.append(
            {
                **row,
                "video": str(video),
                "video_sha256": sha,
                "video_size": video.stat().st_size,
                "source_frames": pre["decoded_frames"],
                "video_metadata": pre["video"],
                "annotation_dir": str(folder),
                "mask_bundle_count": len(bundles),
                "mask_bundle_hashes": [
                    {"file": str(p.relative_to(folder)), "sha256": digest(p)}
                    for p in bundles
                ],
                "caption": q["analysis"].get("caption", ""),
                "semantic_verified": False,
            }
        )
    if not rows and not config.get("curation_only"):
        raise ValueError("No eligible clips")
    source_exclusions = [
        {
            "source_sha256": r["sha"],
            "reason": json.loads(r["result"])["excluded_reason"],
        }
        for r in db.execute("SELECT sha,result FROM prepared")
        if json.loads(r["result"])["excluded_reason"]
    ]
    manifest = {
        "schema_version": 1,
        "source_exclusions": source_exclusions,
        "included": rows,
        "included_count": len(rows),
        "excluded": excluded,
        "excluded_count": len(excluded),
        "quality_scope": "Automated structural QA; semantic identities remain unverified",
    }
    if "method" in config:
        manifest["method"] = config["method"]
    target = root / "dataset_manifest.json"
    if target.exists():
        if json.loads(target.read_text()) != manifest:
            raise ValueError("Frozen dataset changed; use a new root")
    else:
        atomic(target, manifest)
    from .csv_dataset import write_csv

    write_csv(root / "dataset.csv", rows)
    return manifest


@contextmanager
def owned_root(root, config):
    if (
        root.exists()
        and any(root.iterdir())
        and not (root / "pipeline-config.json").exists()
    ):
        raise ValueError("Execution root must be empty or belong to this pipeline")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = root / "pipeline-config.json"
        if file.exists() and json.loads(file.read_text()) != config:
            raise ValueError("Pipeline configuration changed; use a new root")
        if not file.exists():
            atomic(file, config)
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an isolated Qwen/SAM worker")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    annotation_worker(
        args.root, json.loads(args.config.read_text()), args.worker, args.workers
    )
