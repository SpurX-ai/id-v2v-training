"""Recover a missing logo using its observed Qwen box, retaining text/thresholds.

Normal SAM sessions are untouched. Geometric conditioning is tried only when
no confident mask overlaps the observed anchor box. A failed geometric attempt
restores the original text state before temporal propagation.
"""

from __future__ import annotations
import hashlib
import json
import math
import re

POLICY = "observed_logo_box_recovery_v3"


def anchor_for(proposals, start, end):
    observed = [
        o
        for o in proposals
        if type(o.get("reference_frame")) is int and start <= o["reference_frame"] < end
    ]
    if not observed:
        return start + (end - start) // 2
    return observed[0]["reference_frame"]


def boxes_at(proposals, frame, prompt):
    if not re.search(r"\b(logo|wordmark|emblem|symbol|brand)\b", prompt, re.I):
        return []
    result = []
    for obj in proposals:
        b = obj.get("bbox_xyxy_norm")
        if (
            obj.get("kind") == "logo"
            and obj.get("reference_frame") == frame
            and isinstance(b, list)
            and len(b) == 4
            and all(
                type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in b
            )
            and b[0] < b[2]
            and b[1] < b[3]
            and b not in result
        ):
            result.append(b)
    return result


def context_sha(source, prompt, frame, boxes):
    return hashlib.sha256(
        json.dumps([POLICY, source, prompt, frame, boxes], sort_keys=True).encode()
    ).hexdigest()


def masks_hit(masks, probabilities, boxes):
    import numpy as np

    numpy = lambda x: (
        x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    )
    masks = numpy(masks)
    probabilities = numpy(probabilities)
    for mask, score in zip(masks, probabilities):
        if float(score) < 0.5:
            continue
        mask = mask.astype(bool)
        area = int(mask.sum())
        if not area:
            continue
        h, w = mask.shape
        for b in boxes:
            x1, y1, x2, y2 = (
                int(b[0] * w),
                int(b[1] * h),
                math.ceil(b[2] * w),
                math.ceil(b[3] * h),
            )
            intersection = int(mask[y1:y2, x1:x2].sum())
            if (
                intersection >= 2
                and intersection / max(1, area) >= 0.1
                and intersection / max(1, (x2 - x1) * (y2 - y1)) >= 0.01
            ):
                return True
    return False


def output_hits(output, boxes):
    return masks_hit(
        output.get("out_binary_masks", []), output.get("out_probs", []), boxes
    )


def encoded_hits(frame, boxes):
    from pycocotools import mask as mask_utils

    masks = []
    scores = []
    for obj in frame.get("objects", []):
        if obj.get("area", 0) <= 0 or obj.get("model_score", 0) < 0.5:
            continue
        rle = dict(obj["rle"])
        rle["counts"] = (
            rle["counts"].encode("ascii")
            if isinstance(rle["counts"], str)
            else rle["counts"]
        )
        masks.append(mask_utils.decode(rle))
        scores.append(obj["model_score"])
    return masks_hit(masks, scores, boxes)


def observed_checks(frames, proposals, start, end, prompt):
    return {
        frame: encoded_hits(frames.get(frame, {}), boxes_at(proposals, frame, prompt))
        for frame in sorted(
            {
                o["reference_frame"]
                for o in proposals
                if start <= o.get("reference_frame", -1) < end
            }
        )
        if boxes_at(proposals, frame, prompt)
    }


def evidence_sha(proposals, start, end, prompt):
    values = [
        (f, boxes_at(proposals, f, prompt))
        for f in sorted(
            {
                o["reference_frame"]
                for o in proposals
                if start <= o.get("reference_frame", -1) < end
            }
        )
        if boxes_at(proposals, f, prompt)
    ]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def output_frame(output, frame, record, shot, pi, boxes):
    import numpy as np
    from pycocotools import mask as mask_utils

    numpy = lambda x: (
        x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    )
    masks = numpy(output.get("out_binary_masks", []))
    scores = numpy(output.get("out_probs", []))
    ids = numpy(output.get("out_obj_ids", np.arange(len(masks))))
    objects = []
    for mask, score, oid in zip(masks, scores, ids):
        if not masks_hit([mask], [score], boxes):
            continue
        rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
        box = mask_utils.toBbox(rle).tolist()
        area = int(mask_utils.area(rle))
        rle["counts"] = rle["counts"].decode("ascii")
        objects.append(
            dict(
                track_id=f"s{shot:03d}-c{pi:02d}-o{int(oid)}",
                sam_object_id=int(oid),
                rle=rle,
                bbox_xywh=box,
                area=area,
                model_score=float(score),
            )
        )
    return dict(
        source_frame_index=frame,
        time_seconds=record["frames"][frame]["time_seconds"],
        objects=objects,
        absence_meaning="unobserved, not necessarily occluded",
    )


def merge_predictions(base, extra, record, shot, pi):
    """Retain healthy primary masks; associate native repair masks by overlap."""
    import copy
    from pycocotools import mask as mu

    def overlap(a, b):
        x = dict(a["rle"])
        y = dict(b["rle"])
        for r in (x, y):
            r["counts"] = (
                r["counts"].encode() if isinstance(r["counts"], str) else r["counts"]
            )
        iou = float(mu.iou([x], [y], [False])[0, 0])
        intersection = iou * (a["area"] + b["area"]) / (1 + iou)
        return max(iou, intersection / max(1, min(a["area"], b["area"])) * 0.75)

    ids = {int(o["sam_object_id"]) for f in base.values() for o in f.get("objects", [])}
    votes = {}
    for frame, f in extra.items():
        for b in f.get("objects", []):
            if b.get("model_score", 0) < 0.5:
                continue
            for a in base.get(frame, {}).get("objects", []):
                if a.get("model_score", 0) >= 0.5:
                    value = overlap(a, b)
                    if value >= 0.5:
                        key = (int(b["sam_object_id"]), int(a["sam_object_id"]))
                        votes[key] = votes.get(key, 0) + value
    mapping = {}
    used = set()
    for (b, a), _ in sorted(votes.items(), key=lambda item: -item[1]):
        if b not in mapping and a not in used:
            mapping[b] = a
            used.add(a)
    next_id = max(ids, default=-1) + 1
    added = 0
    result = copy.deepcopy(base)
    for frame, f in extra.items():
        if frame not in result:
            continue
        current = result[frame]["objects"]
        for obj in f.get("objects", []):
            if obj.get("model_score", 0) < 0.5 or obj.get("area", 0) <= 0:
                continue
            if any(
                a.get("model_score", 0) >= 0.5 and overlap(a, obj) >= 0.5
                for a in current
            ):
                continue
            old_id = int(obj["sam_object_id"])
            if old_id not in mapping:
                mapping[old_id] = next_id
                next_id += 1
            item = copy.deepcopy(obj)
            item["sam_object_id"] = mapping[old_id]
            item["track_id"] = f"s{shot:03d}-c{pi:02d}-o{mapping[old_id]}"
            current[:] = [
                a
                for a in current
                if a.get("model_score", 0) >= 0.5
                or int(a["sam_object_id"]) != mapping[old_id]
            ]
            current.append(item)
            added += 1
    return result, added


def cache_acceptable(concept, proposals, start, end, source):
    prompt = concept.get("prompt", "")
    anchor = anchor_for(proposals, start, end)
    boxes = boxes_at(proposals, anchor, prompt)
    if not boxes:
        return True
    policy = [r for r in concept.get("recovery", []) if r.get("method") == POLICY]
    old_box = [
        r
        for r in concept.get("recovery", [])
        if str(r.get("method", "")).startswith("observed_logo_box_recovery_")
        and r.get("box_used")
    ]
    if old_box and old_box[-1].get("method") != POLICY:
        return False
    validations = [
        r
        for r in concept.get("recovery", [])
        if r.get("method") == "observed_logo_anchor_validation_v1"
    ]
    if validations and validations[-1].get("observed_evidence_sha256") != evidence_sha(
        proposals, start, end, prompt
    ):
        return False
    if policy and policy[-1].get("box_used"):
        entry = policy[-1]
        at = entry["conditioning_source_frame"]
        if entry.get("input_sha256") != context_sha(
            source, prompt, at, boxes_at(proposals, at, prompt)
        ):
            return False
    frames = {
        f["source_frame_index"]: f
        for f in concept.get("frames", [])
        if isinstance(f, dict)
    }
    return all(observed_checks(frames, proposals, start, end, prompt).values())


def exact_rgb_reverse(video, reverse):
    """Reverse decoded RGB, avoiding YUV/color-metadata round trips.

    The native decoder defines the source RGB. libx264rgb losslessly stores
    those exact samples; a full decoded-frame hash audit remains mandatory.
    This helper runs only for the existing missing-logo temporal repair path.
    """
    import av

    frames = []
    expected = []
    with av.open(str(video)) as source:
        rate = source.streams.video[0].average_rate or 30
        for frame in source.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            frames.append(rgb)
            expected.append(hashlib.sha256(rgb.tobytes()).hexdigest())
    if not frames:
        raise ValueError("Reverse recovery has no source frames")
    with av.open(str(reverse), "w") as output:
        stream = output.add_stream("libx264rgb", rate=rate)
        stream.width = frames[0].shape[1]
        stream.height = frames[0].shape[0]
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0", "preset": "ultrafast", "threads": "2"}
        for index, rgb in enumerate(reversed(frames)):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    actual = []
    with av.open(str(reverse)) as source:
        for frame in source.decode(video=0):
            actual.append(hashlib.sha256(frame.to_image().tobytes()).hexdigest())
    if expected != actual[::-1]:
        raise ValueError("Reverse recovery changed decoded RGB pixels")
    return dict(
        codec="libx264rgb",
        pixel_format="rgb24",
        frames=len(expected),
        all_source_rgb_frames_identical=True,
        forward_rgb_sequence_sha256=hashlib.sha256(
            "".join(expected).encode()
        ).hexdigest(),
    )


def collect_grounded(
    original,
    predictor,
    video,
    prompt,
    anchor,
    start,
    end,
    record,
    rel,
    shot,
    pi,
    proposals,
    reuser=None,
    temporal_repair=True,
):
    from contextlib import ExitStack

    handle = predictor.handle_request
    events = []
    conditioning = ExitStack()
    snapshots = {}
    tracker_at_entry = getattr(getattr(predictor, "model", None), "tracker", None)
    original_add = (
        tracker_at_entry.add_new_masks if tracker_at_entry is not None else None
    )
    import inspect

    add_signature = (
        inspect.signature(original_add) if original_add is not None else None
    )

    def request(value):
        output = handle(value)
        if value.get("type") != "add_prompt" or value.get("text") != prompt:
            return output
        frame = start + value["frame_index"]
        boxes = boxes_at(proposals, frame, prompt)
        event = dict(
            conditioning_source_frame=frame,
            boxes_xyxy_norm=boxes,
            box_used=False,
            input_sha256=context_sha(record["sha256"], prompt, frame, boxes),
        )
        events.append(event)
        if not boxes:
            return output
        if output_hits(output["outputs"], boxes):
            event["text_mask_matched"] = True
            return output
        tracker = getattr(getattr(predictor, "model", None), "tracker", None)
        if tracker is not None:
            from sam_conditioning_recovery import preserve_new_object_conditioning

            if (
                "inference_state"
                not in inspect.signature(tracker.add_new_masks).parameters
            ):
                tracker.add_new_masks.__signature__ = add_signature
            marks = conditioning.enter_context(
                preserve_new_object_conditioning(tracker)
            )
            # Preserve signature introspection if the original lifecycle later
            # invokes its own nested conditioning recovery.
            tracker.add_new_masks.__signature__ = add_signature
            event["new_object_conditioning_preserved"] = True
        geometric = dict(
            value,
            bounding_boxes=[[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes],
            bounding_box_labels=[1] * len(boxes),
        )
        # A visual exemplar may encode a crop. Bypass optimized image caches for
        # this request so the prompt-independent cache contract stays strict.
        enabled = reuser.enabled if reuser is not None else None
        try:
            if reuser is not None:
                reuser.enabled = False
            recovered = handle(geometric)
        finally:
            if reuser is not None:
                reuser.enabled = enabled
        if output_hits(recovered["outputs"], boxes):
            event.update(box_used=True, text_mask_matched=False, box_mask_matched=True)
            if temporal_repair:
                snapshots[frame] = output_frame(
                    recovered["outputs"], frame, record, shot, pi, boxes
                )
            return recovered
        event.update(
            text_mask_matched=False, box_mask_matched=False, restored_text_state=True
        )
        conditioning.close()
        return handle(value)

    predictor.handle_request = request
    try:
        frames, used, recovery = original(
            predictor, video, prompt, anchor, start, end, record, rel, shot, pi
        )
    finally:
        conditioning.close()
        if tracker_at_entry is not None:
            tracker_at_entry.add_new_masks = original_add
        predictor.handle_request = handle
    if any(e["boxes_xyxy_norm"] for e in events):
        recovery = list(recovery) + [
            dict(
                events[-1],
                method=POLICY,
                attempts=events,
                normal_precision_text_frames_thresholds_unchanged=True,
            )
        ]
    if temporal_repair:
        missing_snapshots = {
            f: item
            for f, item in snapshots.items()
            if not encoded_hits(frames.get(f, {}), boxes_at(proposals, f, prompt))
        }
        if missing_snapshots:
            frames, added = merge_predictions(
                frames, missing_snapshots, record, shot, pi
            )
        else:
            added = 0
        checks = observed_checks(frames, proposals, start, end, prompt)
        if checks and not all(checks.values()):
            import copy, tempfile
            from pathlib import Path

            notes = dict(
                method="lossless_reverse_logo_repair_v1",
                conditioning_source_frame=start + anchor,
                direct_anchor_masks_retained=added,
            )
            # The forward pass on a losslessly reversed shot supplies the
            # missing temporal direction without changing any source pixels.
            with tempfile.TemporaryDirectory(
                prefix=".logo-reverse-", dir=Path(video).parent
            ) as tmp:
                reverse = Path(tmp) / "reverse.mp4"
                notes["exact_rgb_reverse"] = exact_rgb_reverse(video, reverse)
                notes["all_source_rgb_frames_identical"] = True
                rev_record = copy.deepcopy(record)
                rev_record["sha256"] = hashlib.sha256(
                    (record["sha256"] + f":reverse:{start}:{end}").encode()
                ).hexdigest()
                rev_record["frames"] = [
                    dict(record["frames"][end - 1 - i], frame_index=i)
                    for i in range(end - start)
                ]
                rev_record["decoded_frames"] = end - start
                rev_record["cut_candidates"] = []
                rev_proposals = [
                    dict(o, reference_frame=end - 1 - o["reference_frame"])
                    for o in proposals
                    if start <= o["reference_frame"] < end
                ]
                reverse_frames, _, reverse_recovery = collect_grounded(
                    original,
                    predictor,
                    reverse,
                    prompt,
                    end - start - 1 - anchor,
                    0,
                    end - start,
                    rev_record,
                    rel + "#reverse",
                    shot,
                    pi,
                    rev_proposals,
                    reuser=reuser,
                    temporal_repair=False,
                )
                mapped = {}
                for index, item in reverse_frames.items():
                    source = end - 1 - index
                    mapped[source] = dict(
                        item,
                        source_frame_index=source,
                        time_seconds=record["frames"][source]["time_seconds"],
                    )
                frames, count = merge_predictions(frames, mapped, record, shot, pi)
                notes.update(
                    added_object_frames=count, reverse_recovery=reverse_recovery
                )
            recovery = list(recovery) + [notes]
        # Never discard a confident native mask at a reviewed evidence anchor
        # merely because temporal propagation failed to emit it again.
        missing = [
            f
            for f, ok in observed_checks(frames, proposals, start, end, prompt).items()
            if not ok
        ]
        repaired = []
        for frame in missing[:4]:
            boxes = boxes_at(proposals, frame, prompt)
            session = handle(
                dict(
                    type="start_session",
                    resource_path=str(video),
                    offload_video_to_cpu=True,
                )
            )["session_id"]
            try:
                enabled = reuser.enabled if reuser is not None else None
                try:
                    if reuser is not None:
                        reuser.enabled = False
                    out = handle(
                        dict(
                            type="add_prompt",
                            session_id=session,
                            frame_index=frame - start,
                            text=prompt,
                            bounding_boxes=[
                                [b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes
                            ],
                            bounding_box_labels=[1] * len(boxes),
                        )
                    )["outputs"]
                finally:
                    if reuser is not None:
                        reuser.enabled = enabled
                if output_hits(out, boxes):
                    snapshot = output_frame(out, frame, record, shot, pi, boxes)
                    frames, _ = merge_predictions(
                        frames, {frame: snapshot}, record, shot, pi
                    )
                    repaired.append(frame)
            finally:
                handle(dict(type="close_session", session_id=session))
        if checks:
            recovery = list(recovery) + [
                dict(
                    method="observed_logo_anchor_validation_v1",
                    direct_anchor_repairs=repaired,
                    observed_anchor_masks=observed_checks(
                        frames, proposals, start, end, prompt
                    ),
                    observed_evidence_sha256=evidence_sha(
                        proposals, start, end, prompt
                    ),
                )
            ]
    return frames, used, recovery
