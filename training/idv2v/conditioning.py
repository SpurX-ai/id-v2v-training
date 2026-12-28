"""Public all-object relighting, normals and full-scene depth estimators."""

from __future__ import annotations
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
from .normal_assets import normal_assets
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
from safetensors.torch import load_file
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class ObjectConditions:
    def __init__(self, models: Path, relit_steps=25, crop_size=512, device="cuda:0"):
        normal_source, normal_weights = normal_assets()
        self.device = torch.device(device)
        self.relit_steps = relit_steps
        self.crop_size = crop_size
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            models / "sd15",
            torch_dtype=torch.float16,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
        unet = self.pipe.unet
        old = unet.conv_in
        conv = torch.nn.Conv2d(
            8, old.out_channels, old.kernel_size, old.stride, old.padding
        ).to(old.weight)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, :4].copy_(old.weight)
            conv.bias.copy_(old.bias)
        unet.conv_in = conv
        delta = load_file(str(models / "iclight/iclight_sd15_fc.safetensors"))
        current = unet.state_dict()
        if set(delta) != set(current):
            raise ValueError(
                "IC-Light offset weights do not match the selected SD1.5 model"
            )
        unet.load_state_dict({k: current[k] + delta[k] for k in current}, strict=True)
        original_forward = unet.forward

        def forward(sample, timestep, encoder_hidden_states, **kwargs):
            attention = kwargs.pop("cross_attention_kwargs", None)
            if not attention or "concat_conds" not in attention:
                raise ValueError("IC-Light foreground condition is missing")
            condition = attention["concat_conds"].to(sample)
            if sample.shape[0] % condition.shape[0]:
                raise ValueError("Foreground batch does not match denoising batch")
            condition = torch.cat(
                [condition] * (sample.shape[0] // condition.shape[0]), dim=0
            )
            return original_forward(
                torch.cat([sample, condition], dim=1),
                timestep,
                encoder_hidden_states,
                **kwargs,
            )

        unet.forward = forward
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config,
            algorithm_type="sde-dpmsolver++",
            use_karras_sigmas=True,
        )
        self.pipe.to(self.device)
        self.pipe.vae.to(dtype=torch.bfloat16)
        self.pipe.set_progress_bar_config(disable=True)
        sys.path.insert(0, str(normal_source))
        try:
            from models.dsine.v02 import DSINE_v02
            from utils.projection import intrins_from_fov
        finally:
            sys.path.pop(0)

        self.intrins_from_fov = intrins_from_fov
        args = SimpleNamespace(
            NNET_encoder_B=5,
            NNET_decoder_NF=2048,
            NNET_decoder_BN=False,
            NNET_decoder_down=8,
            NNET_learned_upsampling=True,
            NRN_prop_ps=5,
            NRN_num_iter_train=5,
            NRN_num_iter_test=5,
            NRN_ray_relu=True,
            NNET_output_dim=3,
            NNET_feature_dim=64,
            NNET_hidden_dim=64,
        )
        self.normal_model = DSINE_v02(args)
        # Keep the geometry grid on the same device as the estimator during offload.
        if "pixel_coords" not in self.normal_model._buffers:
            coords = self.normal_model.pixel_coords
            del self.normal_model.pixel_coords
            self.normal_model.register_buffer("pixel_coords", coords, persistent=False)
        self.normal_model.to(self.device).eval()
        state = torch.load(normal_weights, map_location="cpu", weights_only=True)["model"]
        self.normal_model.load_state_dict(state, strict=True)
        self.depth_processor = AutoImageProcessor.from_pretrained(
            models / "depth", local_files_only=True, use_fast=False
        )
        self.depth_model = (
            AutoModelForDepthEstimation.from_pretrained(
                models / "depth", local_files_only=True
            )
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def geometry(self, image: Image.Image):
        w, h = image.size
        # Full-frame normals preserve scene context. Apply object masks after estimation.
        scale = min(1, 768 / max(w, h))
        sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
        small = image.resize((sw, sh), Image.Resampling.LANCZOS)
        x = (
            torch.from_numpy(np.array(small).copy())
            .permute(2, 0, 1)[None]
            .float()
            .to(self.device)
            / 255
        )
        padw, padh = (-sw) % 32, (-sh) % 32
        x = F.pad(x, (0, padw, 0, padh))
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        k = self.intrins_from_fov(new_fov=60, H=sh, W=sw, device=self.device)[None]
        normals = self.normal_model((x - mean) / std, intrins=k)[-1][:, :, :sh, :sw]
        normals = F.normalize(
            F.interpolate(normals, size=(h, w), mode="bilinear", align_corners=False),
            dim=1,
        )
        normals = normals[0].permute(1, 2, 0).cpu().numpy()
        inputs = self.depth_processor(images=image, return_tensors="pt").to(self.device)
        depth = self.depth_model(**inputs).predicted_depth[:, None]
        depth = (
            F.interpolate(depth, size=(h, w), mode="bicubic", align_corners=False)[0, 0]
            .cpu()
            .numpy()
        )
        if not np.isfinite(depth).all() or not np.isfinite(normals).all():
            raise ValueError("Nonfinite geometry prediction")
        return normals, depth

    @torch.inference_mode()
    def relight(self, objects):
        """objects are (RGB crop with gray background, prompt, stable track key)."""
        s = self.crop_size
        images = []
        transforms = []
        for image, _, _ in objects:
            w, h = image.size
            ratio = min(s / w, s / h)
            nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
            canvas = Image.new("RGB", (s, s), (127, 127, 127))
            left, top = (s - nw) // 2, (s - nh) // 2
            canvas.paste(image.resize((nw, nh), Image.Resampling.LANCZOS), (left, top))
            images.append(np.array(canvas))
            transforms.append((left, top, nw, nh, w, h))
        pixels = (
            torch.from_numpy(np.stack(images))
            .permute(0, 3, 1, 2)
            .to(self.device, dtype=self.pipe.vae.dtype)
            / 127
            - 1
        )
        foreground = (
            self.pipe.vae.encode(pixels).latent_dist.mode()
            * self.pipe.vae.config.scaling_factor
        )
        gradient = np.tile(np.linspace(255, 0, s, dtype=np.float32)[:, None], (1, s))
        top_light = np.stack([gradient] * 3, axis=-1).astype(np.uint8)
        background = (
            torch.from_numpy(top_light)
            .permute(2, 0, 1)[None]
            .to(self.device, dtype=self.pipe.vae.dtype)
            / 127
            - 1
        )
        background = (
            self.pipe.vae.encode(background).latent_dist.mode()
            * self.pipe.vae.config.scaling_factor
        )
        background = background.repeat(len(images), 1, 1, 1)
        generators = [
            torch.Generator(device=self.device).manual_seed(
                int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            )
            for _, _, key in objects
        ]
        result = self.pipe(
            image=background,
            prompt=[
                prompt
                + ", neutral white regular overhead lighting, preserve exact object appearance"
                for _, prompt, _ in objects
            ],
            negative_prompt=[
                "deformed, altered text, altered logo, changed shape, colored lighting"
            ]
            * len(images),
            strength=0.9,
            num_inference_steps=round(self.relit_steps / 0.9),
            guidance_scale=2,
            generator=generators,
            cross_attention_kwargs={"concat_conds": foreground},
            output_type="latent",
        ).images
        decoded = self.pipe.vae.decode(
            result.to(self.pipe.vae.dtype) / self.pipe.vae.config.scaling_factor
        ).sample
        if not torch.isfinite(decoded).all():
            raise ValueError("IC-Light produced nonfinite relit pixels")
        arrays = (
            ((decoded.float().clamp(-1, 1) + 1) * 127.5)
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        result = [Image.fromarray(array) for array in arrays]
        return [
            out.crop((l, t, l + nw, t + nh)).resize((w, h), Image.Resampling.LANCZOS)
            for out, (l, t, nw, nh, w, h) in zip(result, transforms)
        ]
