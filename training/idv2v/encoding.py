"""Wan latent normalization and the pretrained 96-channel VACE condition layout."""

from __future__ import annotations
import torch


@torch.inference_mode()
def encode(vae, video):
    z = vae.encode(video).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean, device=z.device, dtype=torch.float32)[
        None, :, None, None, None
    ]
    std = torch.tensor(vae.config.latents_std, device=z.device, dtype=torch.float32)[
        None, :, None, None, None
    ]
    return ((z.float() - mean) / std).to(video.dtype)


@torch.inference_mode()
def control_latents(vae, condition, generation_mask, *, inactive_latents=None):
    """Optionally reuse encode(condition*(1-mask)) for identical known pixels/masks.

    The caller must guarantee identical masked input, VAE, dtype and device.
    This is a per-window reuse only; no VAE state or persistent cache is shared.
    """
    if condition.ndim != 5 or generation_mask.shape != condition[:, :1].shape:
        raise ValueError("Expected matching B,C,T,H,W condition and generation mask")
    mask = generation_mask.to(condition)
    inactive = (
        encode(vae, condition * (1 - mask))
        if inactive_latents is None
        else inactive_latents
    )
    reactive = encode(vae, condition * mask)
    if (
        inactive.shape != reactive.shape
        or inactive.dtype != reactive.dtype
        or inactive.device != reactive.device
    ):
        raise ValueError(
            "Reused inactive latent must match the reactive latent shape, dtype and device"
        )
    b, _, t, h, w = mask.shape
    if b != 1 or h % 8 or w % 8:
        raise ValueError(
            "Cache encoding expects one video at a resolution divisible by eight"
        )
    packed = (
        mask[0, 0]
        .reshape(t, h // 8, 8, w // 8, 8)
        .permute(2, 4, 0, 1, 3)
        .flatten(0, 1)[None]
    )
    packed = packed[:, :, ::4]
    if packed.shape[2] != inactive.shape[2]:
        raise ValueError("Mask temporal stride does not match the causal Wan VAE")
    context = torch.cat([inactive, reactive, packed], dim=1)
    if context.shape[1] != 96:
        raise ValueError(
            "Pretrained VACE expects 32 video-latent plus 64 mask channels"
        )
    return context


def pixels(images, device="cuda:0", dtype=torch.bfloat16):
    import numpy as np

    return (
        torch.from_numpy(np.stack([np.array(x).copy() for x in images]))
        .permute(3, 0, 1, 2)[None]
        .to(device, dtype=dtype)
        / 127.5
        - 1
    )


@torch.inference_mode()
def encode_window(vae, groups, device="cuda:0"):
    """Encode exactly the controls used for training and their inference counterpart."""
    rgb, relit, normal, depths, source_objects = groups
    target = pixels(rgb, device=device, dtype=torch.float32)
    latent = encode(vae, target).to(torch.bfloat16).cpu()
    mask = torch.ones_like(target[:, :1])
    mask[:, :, 0] = 0
    inactive = encode(vae, target * (1 - mask))
    contexts = []
    for condition in (relit, normal, depths):
        condition[0].close()
        condition[0] = rgb[0].copy()
        context = control_latents(
            vae,
            pixels(condition, device=device, dtype=torch.float32),
            mask,
            inactive_latents=inactive,
        )
        contexts.append(context.to(torch.bfloat16).cpu())
    inference_controls = None
    if source_objects:
        source_objects[0].close()
        source_objects[0] = rgb[0].copy()
        original = (
            control_latents(
                vae,
                pixels(source_objects, device=device, dtype=torch.float32),
                mask,
                inactive_latents=inactive,
            )
            .to(torch.bfloat16)
            .cpu()
        )
        inference_controls = [original, contexts[1], contexts[2]]
    return latent, contexts, inference_controls
