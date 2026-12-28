"""Resolve independently licensed normal estimation assets outside the repository."""

import os
from pathlib import Path


def normal_assets():
    """Require an upstream checkout and a trusted checkpoint. Never fetch either."""
    source = os.environ.get("IDV2V_DSINE_ROOT")
    weights = os.environ.get("IDV2V_DSINE_WEIGHTS")
    if not source or not weights:
        raise RuntimeError(
            "Set IDV2V_DSINE_ROOT and IDV2V_DSINE_WEIGHTS before preparing normals. "
            "See the training prerequisites in README.md."
        )
    root, checkpoint = (Path(x).expanduser().resolve() for x in (source, weights))
    for relative in (
        "models/dsine/v02.py",
        "models/dsine/submodules.py",
        "models/conv_encoder_decoder/submodules.py",
        "utils/projection.py",
        "utils/rotation.py",
    ):
        if not (root / relative).is_file():
            raise FileNotFoundError(f"IDV2V_DSINE_ROOT is missing {relative}")
    if not checkpoint.is_file():
        raise FileNotFoundError("IDV2V_DSINE_WEIGHTS must point to a checkpoint file")
    return root, checkpoint
