"""Lossless CPU placement of frozen backbone blocks between their executions.

Install only after DDP initialization. The original forward, precision, shapes,
weights and gradient calculations are unchanged; trainable controls stay on GPU.
"""

import torch


def install_frozen_block_streaming(model, count=16, event=None):
    if getattr(model, "_frozen_block_streaming", None):
        return model._frozen_block_streaming
    blocks = list(model.blocks)[-min(count, len(model.blocks)) :]
    if not blocks or count < 1:
        raise ValueError("Expected at least one frozen backbone block")
    all_parameters = [p for block in blocks for p in block.parameters()]
    if any(p.requires_grad for p in all_parameters):
        raise ValueError("CPU streaming is restricted to frozen backbone blocks")
    # Checkpoint recomputation can retain direct references to FP32 norm
    # parameters. Their device must stay fixed. Linear backward retains matrix
    # views, so stream only the large frozen Linear weights, keeping biases,
    # normalization and modulation parameters on their original GPU.
    selected = {
        id(block): [
            module.weight
            for module in block.modules()
            if isinstance(module, torch.nn.Linear)
        ]
        for block in blocks
    }
    parameters = [p for block in blocks for p in selected[id(block)]]
    if not parameters:
        raise ValueError("Expected frozen Linear weights to stream")
    device = parameters[0].device
    if device.type != "cuda" or any(p.device != device for p in parameters):
        raise ValueError("Install after DDP with frozen blocks on their local GPU")
    versions = {id(p): p._version for p in parameters}
    identities = [id(p) for p in parameters]
    before = torch.cuda.memory_allocated(device)
    cpu_weights = {}

    def before_forward(block, args):
        with torch.no_grad():
            for p in selected[id(block)]:
                p.data = cpu_weights[id(p)].to(device=device)

    def after_forward(block, args, output):
        with torch.no_grad():
            for p in selected[id(block)]:
                # Frozen weights never acquire updates on the device. Keep
                # their original CPU storage instead of copying it back.
                if p._version != versions[id(p)]:
                    raise RuntimeError("A streamed frozen weight was modified")
                p.data = cpu_weights[id(p)]
        return output

    hooks = []
    for block in blocks:
        hooks.append(block.register_forward_pre_hook(before_forward))
        # Non-reentrant checkpoint recomputation exits forward early with an
        # internal exception. Always release weights on that path as well.
        hooks.append(block.register_forward_hook(after_forward, always_call=True))
        with torch.no_grad():
            for p in selected[id(block)]:
                p.data = p.data.to(device="cpu")
                cpu_weights[id(p)] = p.data
    current = [p for block in blocks for p in selected[id(block)]]
    if [id(p) for p in current] != identities or any(
        p._version != versions[id(p)] for p in current
    ):
        raise RuntimeError("CPU placement changed parameter identity or version")
    torch.cuda.empty_cache()
    result = {
        "blocks": len(blocks),
        "parameters": sum(p.numel() for p in current),
        "weight_bytes": sum(p.numel() * p.element_size() for p in current),
        "allocated_before_GiB": before / 2**30,
        "allocated_after_GiB": torch.cuda.memory_allocated(device) / 2**30,
        "precision_unchanged": True,
        "trainable_parameters_offloaded": False,
        "linear_weights_only": True,
        "normalization_and_bias_parameters_remain_GPU": True,
        "frozen_cpu_storage_reused": True,
    }
    model._frozen_block_streaming = result
    model._frozen_block_streaming_hooks = hooks
    if event:
        event("frozen_backbone_block_streaming_installed", **result)
    return result
