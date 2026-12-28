"""Preserve annotation history and reuse only SAM outputs with identical inputs."""

from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


def archive_qwen(folder):
    path = folder / "qwen.json"
    if not path.exists():
        return
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    dest = folder / "history" / ("before-" + digest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in folder.iterdir():
        if f.is_file() and (
            f.name == "qwen.json" or f.name.startswith("event-review-")
        ):
            if not (dest / f.name).exists():
                shutil.copy2(f, dest / f.name)
    # Durable recovery points to the complete prior annotation, never deletes it.
    atomic(
        path,
        dict(
            status="reprocessing",
            previous_annotation=str(dest / "qwen.json"),
            training_eligible=False,
            updated_at=time.time(),
        ),
    )


def _key(source, prompt, bounds, anchor):
    return hashlib.sha256(
        json.dumps([source, prompt, bounds, anchor], ensure_ascii=False).encode()
    ).hexdigest()


def reuse_complete_sam(folder, qwen, ranges):
    """Bind unchanged legacy results without loading SAM or recoding video."""
    previous = read(folder / "sam-status.json", {})
    if (
        previous.get("status") != "completed"
        or previous.get("source_sha256") != qwen["source_sha256"]
    ):
        return None
    prompts = {}
    for obj in qwen["analysis"]["objects"]:
        prompts.setdefault(obj["sam_prompt"].strip().lower(), []).append(obj)
    expected = []
    for shot, (start, end) in enumerate(ranges):
        if end - start < 2:
            continue
        for pi, (prompt, proposals) in enumerate(prompts.items()):
            from sam_grounding import anchor_for

            anchor = anchor_for(proposals, start, end)
            expected.append(
                (
                    folder / "sam" / f"shot-{shot:03d}" / f"concept-{pi:02d}.json",
                    prompt,
                    [start, end],
                    anchor,
                    proposals,
                )
            )
    active = list((folder / "sam").glob("shot-*/concept-*.json"))
    if len(active) != len(expected) or len(previous.get("concepts", [])) != len(
        expected
    ):
        return None
    from sam_grounding import cache_acceptable

    for path, prompt, bounds, anchor, proposals in expected:
        item = read(path, {})
        if (
            item.get("status") != "completed"
            or item.get("prompt") != prompt
            or item.get("shot_source_range") != bounds
            or item.get("requested_anchor_source_frame") != anchor
        ):
            return None
        if not cache_acceptable(item, proposals, *bounds, qwen["source_sha256"]):
            return None
    result = bind_status(previous, qwen)
    result["semantic_cache_reuse"] = "identical_source_prompt_shot_requested_anchor"
    return result


def prepare_cache(folder, qwen, record, ranges):
    pool = folder / "sam-evidence-cache"
    pool.mkdir(exist_ok=True)
    desired = {}
    contexts = {}
    prompts = {}
    for obj in qwen["analysis"]["objects"]:
        prompts.setdefault(obj["sam_prompt"].strip().lower(), []).append(obj)
    for shot, (start, end) in enumerate(ranges):
        if end - start < 2:
            continue
        for pi, (prompt, proposals) in enumerate(prompts.items()):
            from sam_grounding import anchor_for

            anchor = anchor_for(proposals, start, end)
            key = _key(qwen["source_sha256"], prompt, [start, end], anchor)
            desired[folder / "sam" / f"shot-{shot:03d}" / f"concept-{pi:02d}.json"] = (
                key
            )
            contexts[key] = (proposals, start, end)
    # Archive first, then rebuild active paths. This also removes obsolete extra
    # concept files from structural QA without destroying their recoverable data.
    for path in list((folder / "sam").glob("shot-*/concept-*.json")):
        raw = path.read_bytes()
        content = hashlib.sha256(raw).hexdigest()
        try:
            old = json.loads(raw)
            if (
                old.get("status") != "completed"
                or type(old.get("requested_anchor_source_frame")) is not int
            ):
                raise ValueError("incomplete or unbound cache")
            key = _key(
                qwen["source_sha256"],
                old["prompt"],
                old["shot_source_range"],
                old["requested_anchor_source_frame"],
            )
        except (ValueError, KeyError):
            key = "unusable"
        target = pool / (key + "." + content + ".json")
        if target.exists():
            path.unlink()
        else:
            path.replace(target)
    for path, key in desired.items():
        candidates = sorted(pool.glob(key + ".*.json"))
        from sam_grounding import cache_acceptable

        proposals, start, end = contexts[key]
        candidates = [
            p
            for p in candidates
            if cache_acceptable(read(p), proposals, start, end, qwen["source_sha256"])
        ]
        if candidates:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Reusing a different concept slot must not reuse its old track-ID
            # prefix: a newly generated concept could otherwise collide with it.
            data = read(candidates[0])
            shot = int(path.parent.name.split("-")[-1])
            pi = int(path.stem.split("-")[-1])
            changed = False
            for frame in data.get("frames", []):
                if not isinstance(frame, dict):
                    continue
                for obj in frame.get("objects", []):
                    if "sam_object_id" not in obj:
                        continue
                    track = f"s{shot:03d}-c{pi:02d}-o{int(obj['sam_object_id'])}"
                    if obj.get("track_id") != track:
                        obj["track_id"] = track
                        changed = True
            if changed:
                atomic(path, data)
            else:
                os.link(candidates[0], path)
    atomic(
        folder / "sam-cache-layout.json",
        dict(
            sam_target_sha256=qwen["sam_target_sha256"],
            source_sha256=qwen["source_sha256"],
            desired_concepts=len(desired),
            reused_concepts=sum(p.exists() for p in desired),
            updated_at=time.time(),
        ),
    )


def validated_targets(q):
    from qwen_semantics import VERSION, target_fingerprint

    if q.get("semantic_revision") != VERSION or q.get(
        "sam_target_sha256"
    ) != target_fingerprint(q["analysis"]["objects"]):
        raise ValueError(
            "SAM requires the current evidence-grounded Qwen target revision"
        )
    return copy.deepcopy(q["analysis"]["objects"])


def bind_status(value, q):
    from sam_grounding import POLICY

    return dict(
        value,
        semantic_revision=q["semantic_revision"],
        sam_target_sha256=q["sam_target_sha256"],
        grounding_policy=POLICY,
        logo_anchor_policy="ranked_visible_anchor_with_verified_temporal_repairs",
    )
