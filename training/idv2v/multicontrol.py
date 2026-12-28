"""Three aligned controls, one shared pretrained Wan VACE network."""

from __future__ import annotations
import torch
from diffusers import WanVACETransformer3DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput


class MultiControlWan(WanVACETransformer3DModel):
    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image=None,
        control_hidden_states=None,
        control_hidden_states_scale=None,
        return_dict=True,
        attention_kwargs=None,
    ):
        controls = control_hidden_states
        if isinstance(controls, torch.Tensor):
            return super().forward(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_image=encoder_hidden_states_image,
                control_hidden_states=controls,
                control_hidden_states_scale=control_hidden_states_scale,
                return_dict=return_dict,
                attention_kwargs=attention_kwargs,
            )
        if not isinstance(controls, (list, tuple)) or len(controls) != 3:
            raise ValueError("Expected aligned relit, normal and depth controls")
        if attention_kwargs:
            raise ValueError(
                "This training implementation does not use LoRA attention kwargs"
            )
        b, _, t, h, w = hidden_states.shape
        if any(c.shape != (b, self.config.vace_in_channels, t, h, w) for c in controls):
            raise ValueError(
                "All three control latents must align exactly with the video latents"
            )
        scales = control_hidden_states_scale
        if scales is None:
            scales = hidden_states.new_ones(len(self.config.vace_layers))
        if len(scales) != len(self.vace_blocks):
            raise ValueError("Expected one scale per VACE layer")
        rope = self.rope(hidden_states)
        x = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        temb, time_proj, context, image_context = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image
        )
        time_proj = time_proj.unflatten(1, (6, -1))
        if image_context is not None:
            context = torch.cat([image_context, context], dim=1)
        use_checkpoint = torch.is_grad_enabled() and self.gradient_checkpointing
        hints = []
        # Each branch calls the same modules. No copied or independently trained adapters.
        for control in controls:
            c = self.vace_patch_embedding(control).flatten(2).transpose(1, 2)
            branch = []
            for block in self.vace_blocks:
                if use_checkpoint:
                    hint, c = self._gradient_checkpointing_func(
                        block, x, context, c, time_proj, rope
                    )
                else:
                    hint, c = block(x, context, c, time_proj, rope)
                branch.append(hint)
            hints.append(branch)
        mapping = {layer: i for i, layer in enumerate(self.config.vace_layers)}
        for layer, block in enumerate(self.blocks):
            if use_checkpoint:
                x = self._gradient_checkpointing_func(
                    block, x, context, time_proj, rope
                )
            else:
                x = block(x, context, time_proj, rope)
            if layer in mapping:
                j = mapping[layer]
                fused = hints[0][j] + hints[1][j] + hints[2][j]
                if self.config.get("control_fusion", "mean") == "mean":
                    fused = fused / 3
                x = x + fused.to(x.device) * scales[j]
        shift, scale = (
            self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)
        ).chunk(2, dim=1)
        x = (
            self.norm_out(x.float()) * (1 + scale.to(x.device)) + shift.to(x.device)
        ).type_as(x)
        x = self.proj_out(x)
        pt, ph, pw = self.config.patch_size
        x = x.reshape(b, t // pt, h // ph, w // pw, pt, ph, pw, -1)
        result = (
            x.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        )
        return Transformer2DModelOutput(sample=result) if return_dict else (result,)
