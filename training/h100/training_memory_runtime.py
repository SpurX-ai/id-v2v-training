"""Lossless CPU placement for training activations and idle condition models.

Kept outside the conditioning package so unchanged, verified input caches remain
valid. The data/model/precision/optimizer/epoch policy is the original trainer's.
"""

from functools import wraps
from datetime import timedelta
import json
import os
import time

import torch

REVISION = "cpu_saved_activations_frozen_cpu_master_timing_v6"
INPUT_GROUP = None


def event(stage, **extra):
    print(
        json.dumps(
            dict(
                stage=stage,
                rank=int(os.environ.get("RANK", 0)),
                time=time.time(),
                **extra,
            )
        ),
        flush=True,
    )


def initialize_input_group():
    global INPUT_GROUP
    INPUT_GROUP = torch.distributed.new_group(
        backend="gloo", timeout=timedelta(hours=6)
    )
    event("cpu_input_group_ready", input_timeout_hours=6, nccl_timeout_minutes=30)


def input_ready_barrier(**details):
    if int(os.environ.get("WORLD_SIZE", 1)) <= 1:
        return
    if INPUT_GROUP is None:
        raise RuntimeError("CPU input process group is missing")
    started = time.monotonic()
    event("cpu_input_wait_start", **details)
    if (
        details.get("phase") == "training_inputs"
        and os.environ.get("IDV2V_H100_OFFLOAD") == "1"
    ):
        from training.h100 import cooperative_cache

        cooperative_cache.input_barrier(
            INPUT_GROUP, timedelta(hours=6), place_builder, event, **details
        )
    else:
        torch.distributed.monitored_barrier(
            group=INPUT_GROUP, timeout=timedelta(hours=6), wait_all_ranks=True
        )
    event("cpu_input_wait_complete", seconds=time.monotonic() - started, **details)


def place_builder(builder, device):
    """Move weights only; preserve every model's dtype and deterministic inputs."""
    estimator = builder.estimator
    estimator.pipe.to(device)
    estimator.normal_model.to(device)
    estimator.depth_model.to(device)
    builder.vae.to(device)
    builder._memory_runtime_offloaded = str(device) == "cpu"


def install():
    from training.h100 import cooperative_cache
    from training.idv2v.multicontrol import MultiControlWan
    from training.idv2v.online import WindowBuilder, OnlineWindows
    from training.idv2v.conditioning import ObjectConditions

    if getattr(MultiControlWan, "_cpu_activation_runtime", False):
        return
    cooperative_cache.install_exact_relight_memo(ObjectConditions, event)
    original_forward = MultiControlWan.forward

    @wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return original_forward(self, *args, **kwargs)
        number = getattr(self, "_runtime_forward_count", 0) + 1
        self._runtime_forward_count = number
        if number <= 3:
            event(
                "activation_offload_forward_start",
                call=number,
                allocated_gib=torch.cuda.memory_allocated() / 2**30,
            )
        # Native autograd copies preserve saved tensor values exactly. No lower
        # precision, fewer frames, smaller images, or omitted control branches.
        # The non-pinned native path preserves transposed input layouts.
        # Contiguous pinned copies change checkpoint recomputation's linear
        # dispatch. Keep the original autocast cache and gradient arithmetic.
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            result = original_forward(self, *args, **kwargs)
        if number <= 3:
            event(
                "activation_offload_forward_complete",
                call=number,
                allocated_gib=torch.cuda.memory_allocated() / 2**30,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
        return result

    MultiControlWan.forward = forward
    MultiControlWan._cpu_activation_runtime = True
    original_prepare = WindowBuilder.prepare

    @wraps(original_prepare)
    def prepare(self, *args, **kwargs):
        if getattr(self, "_memory_runtime_offloaded", False):
            place_builder(self, self.device)
        return original_prepare(self, *args, **kwargs)

    WindowBuilder.prepare = prepare
    original_getitem = OnlineWindows.__getitem__

    @wraps(original_getitem)
    def getitem(self, index):
        cooperative_cache.register_dataset(self)
        result = original_getitem(self, index)
        builder = self.builder
        if builder is not None and not getattr(
            builder, "_memory_runtime_offloaded", False
        ):
            place_builder(builder, "cpu")
            torch.cuda.empty_cache()
            event(
                "condition_models_offloaded",
                clip=self.entries[index][0]["clip"],
                allocated_gib=torch.cuda.memory_allocated() / 2**30,
            )
        return result

    OnlineWindows.__getitem__ = getitem
    original_release = OnlineWindows.release_builder

    @wraps(original_release)
    def release(self):
        cooperative_cache.close_for_dataset(self)
        return original_release(self)

    OnlineWindows.release_builder = release
    event(
        "training_memory_runtime_installed",
        revision=REVISION,
        activation_cpu_offload=True,
        idle_condition_cpu_offload=True,
        conditioning_cache_key_unchanged=True,
    )
