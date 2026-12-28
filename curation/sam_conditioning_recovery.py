"""Candidate recovery: a newly detected object's first mask is conditioning input."""

from contextlib import contextmanager
import inspect


@contextmanager
def preserve_new_object_conditioning(tracker):
    original = tracker.add_new_masks
    signature = inspect.signature(original)
    # SAM's wrapper forwards attribute reads but does not forward writes.
    # The bound inference method reads its underlying model's flag.
    owner = tracker.model
    events = []

    def add_masks(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        state = bound["inference_state"]
        new_ids = [int(i) for i in bound["obj_ids"] if i not in state["obj_id_to_idx"]]
        old_flag = owner.add_all_frames_to_correct_as_cond
        # Initial masks for new objects can arrive on a frame already propagated
        # for an older object. Preserve their own reference when that object dies.
        if new_ids and not bound.get("reconditioning", False):
            owner.add_all_frames_to_correct_as_cond = True
            events.append({"frame": int(bound["frame_idx"]), "new_object_ids": new_ids})
        try:
            return original(*args, **kwargs)
        finally:
            owner.add_all_frames_to_correct_as_cond = old_flag

    tracker.add_new_masks = add_masks
    try:
        yield events
    finally:
        tracker.add_new_masks = original
