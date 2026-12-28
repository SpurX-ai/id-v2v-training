"""CPU evidence checks. Passing structural checks never approves semantic labels."""

import json
import math
import time
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pipeline import OUT, atomic, record_for


def quality_clip(rel):
    folder = OUT / "clips" / Path(rel).with_suffix("")
    record = record_for(rel)
    q = json.loads((folder / "qwen.json").read_text())
    s = json.loads((folder / "sam-status.json").read_text())
    assert q["status"] == "completed" and s["status"] in ("completed", "skipped")
    assert q["source_sha256"] == record["sha256"], "VLM input hash mismatch"
    report = dict(
        status="completed",
        path=rel,
        checked_at=time.time(),
        source_sha256=record["sha256"],
        training_eligible=False,
        validation_scope="structural and automated evidence checks; semantic review pending",
        dynamic_relevant_proposal=q["analysis"]["dynamic_relevant"],
        dynamic_reasons=q["analysis"].get("dynamic_reasons", []),
        events=q["analysis"].get("events", []),
        issues=[],
        mask_bundles=0,
        object_frame_masks=0,
        removed_track_markers=0,
        nonempty_bundles=0,
        review_batches=len(q.get("event_reviews", [])),
        source_frames=record["decoded_frames"],
        critical_errors=[],
        concepts=[],
    )
    flags = set()
    kinds = {
        o["sam_prompt"].strip().lower(): o["kind"] for o in q["analysis"]["objects"]
    }
    for audit in q.get("event_reviews", []):
        for obj in audit.get("new_objects", []):
            if isinstance(obj.get("sam_prompt"), str):
                kinds.setdefault(
                    obj["sam_prompt"].strip().lower(), obj.get("kind", "unknown")
                )
    coverage = {k: set() for k in ("person", "product", "logo")}
    if s["status"] == "skipped":
        flags.add("non_dynamic_vlm_decision_requires_review")
    else:
        assert s["source_sha256"] == record["sha256"], "SAM input hash mismatch"
        files = sorted(folder.glob("sam/shot-*/concept-*.json"))
        if len(files) != len(s["concepts"]):
            report["critical_errors"].append(
                "Concept file count does not match SAM summary"
            )
        for path in files:
            item = {"file": str(path.relative_to(folder))}
            try:
                d = json.loads(path.read_text())
                start, end = d["shot_source_range"]
                assert d["status"] == "completed" and not d["training_eligible"]
                assert [f["source_frame_index"] for f in d["frames"]] == list(
                    range(start, end)
                ), "Incomplete frame coverage"
                kind = kinds.get(d["prompt"], "unknown")
                nonempty = []
                first_mask = None
                track_areas = {}
                removed = 0
                for frame in d["frames"]:
                    index = frame["source_frame_index"]
                    assert (
                        frame["time_seconds"] == record["frames"][index]["time_seconds"]
                    ), "Timestamp mismatch"
                    visible = False
                    for obj in frame["objects"]:
                        assert obj["rle"]["size"] == [
                            record["video"]["height"],
                            record["video"]["width"],
                        ], "Mask dimensions mismatch"
                        score = obj["model_score"]
                        assert math.isfinite(score) and (
                            score == -10000 or 0 <= score <= 1
                        ), "Unknown model score"
                        rle = {
                            **obj["rle"],
                            "counts": obj["rle"]["counts"].encode("ascii"),
                        }
                        area = int(mask_utils.area(rle))
                        assert area == obj["area"], "Mask area mismatch"
                        assert np.allclose(mask_utils.toBbox(rle), obj["bbox_xywh"]), (
                            "Mask bounding box mismatch"
                        )
                        if score == -10000:
                            removed += 1
                        elif area > 0:
                            visible = True
                            track_areas.setdefault(obj["track_id"], []).append(
                                (index, area)
                            )
                            if first_mask is None:
                                first_mask = rle
                        report["object_frame_masks"] += 1
                    if visible:
                        nonempty.append(index)
                        if kind in coverage:
                            coverage[kind].add(index)
                if first_mask is not None:
                    decoded = mask_utils.decode(first_mask)
                    assert np.array_equal(
                        mask_utils.decode(
                            mask_utils.encode(np.asfortranarray(decoded))
                        ),
                        decoded,
                    )
                    report["nonempty_bundles"] += 1
                jumps = sum(
                    1
                    for seq in track_areas.values()
                    for (i, a), (j, b) in zip(seq, seq[1:])
                    if j == i + 1 and max(a, b) / max(1, min(a, b)) > 4
                )
                if jumps:
                    flags.add("large_mask_area_changes_require_review")
                if removed:
                    flags.add("removed_track_history_not_valid_confidence")
                report["removed_track_markers"] += removed
                report["mask_bundles"] += 1
                item.update(
                    prompt=d["prompt"],
                    kind=kind,
                    shot_source_range=[start, end],
                    nonempty_frames=len(nonempty),
                    removed_track_markers=removed,
                    area_jump_candidates=jumps,
                    recovery=d.get("recovery", []),
                )
            except Exception as exc:
                item["error"] = f"{type(exc).__name__}: {exc}"
                report["critical_errors"].append(
                    {"file": item["file"], "error": item["error"]}
                )
            report["concepts"].append(item)
        if report["nonempty_bundles"] == 0:
            flags.add("no_valid_nonempty_masks")
    report["mask_coverage_frames_by_kind"] = {k: len(v) for k, v in coverage.items()}
    report["proposed_object_kinds"] = sorted(set(kinds.values()))
    for kind in set(kinds.values()) & set(coverage):
        if not coverage[kind] and s["status"] != "skipped":
            flags.add(f"proposed_{kind}_without_valid_mask")
    report["identity_link_candidates"] = [
        v
        for a in q.get("event_reviews", [])
        for v in a.get("identity_link_candidates", [])
    ]
    report["vlm_review_notes"] = [
        v for a in q.get("event_reviews", []) for v in a.get("needs_review", [])
    ]
    if record.get("cut_candidates"):
        flags.add("cut_boundaries_and_cross_shot_identity_unverified")
    if "logo" in kinds.values():
        flags.add("logo_text_and_shape_require_semantic_verification")
    if report["vlm_review_notes"]:
        flags.add("vlm_reported_uncertainty")
    report["issues"] = sorted(flags)
    report["structural_status"] = "failed" if report["critical_errors"] else "passed"
    report["review_priority"] = (
        "critical" if report["critical_errors"] else ("high" if flags else "normal")
    )
    semantic_review = folder / "semantic-review.json"
    if semantic_review.exists():
        report["visual_review"] = json.loads(semantic_review.read_text())
        if report["visual_review"].get("issues"):
            report["review_priority"] = "critical"
    try:
        from quality_preview import preview

        report["temporal_preview"] = str(preview(rel))
    except Exception as exc:
        report["preview_error"] = f"{type(exc).__name__}: {exc}"
    report["next_step"] = (
        "Review temporal mask overlays and verify person/product/logo identities before training."
    )
    atomic(folder / "qc.json", report)
    return report
