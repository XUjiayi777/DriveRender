# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
from collections import OrderedDict

import numpy as np
import torch
from einops import rearrange

from ..diffusion import FlowMatchScheduler


def pack_masks(alpha, motion, first, points):
    """Match each point-cloud latent to its four source masks on the 8x8 VAE grid."""
    masks = [alpha] if motion is None else [alpha, motion]
    masks = torch.from_numpy(np.stack(masks, axis=0)).to(points, non_blocking=True)
    if first:
        masks = torch.cat((masks[:, :1].expand(-1, 3, -1, -1), masks), dim=1)
    return rearrange(masks, "c (f t) (h y) (w x) -> 1 (c t y x) f h w", t=4, y=8, x=8)


class DriveRenderPipeline(torch.nn.Module):
    """Denoise one window using the previous output and projected point cloud."""

    def __init__(self, dit, vae, text_encoder, tokenizer, *, null_history=False):
        super().__init__()
        self.dit = dit
        self.dit_graph = None
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.null_history = null_history
        self._prompts = OrderedDict()
        self.point_cache = None

    @property
    def device(self):
        return self.dit.patch_embedding.weight.device

    @property
    def torch_dtype(self):
        return self.dit.patch_embedding.weight.dtype

    def encode_prompt(self, prompt):
        if prompt in self._prompts:
            self._prompts.move_to_end(prompt)
            return self._prompts[prompt].to(self.device)
        if self.text_encoder is None:
            if self._prompts:
                raise ValueError(
                    "This pipeline was loaded for a different fixed prompt"
                )
            return None
        ids, mask = self.tokenizer(prompt)
        mask = mask.to(self.device)
        context = self.text_encoder(ids.to(self.device), mask)
        context.masked_fill_(mask[:, :, None] == 0, 0)
        self._prompts[prompt] = context.cpu()
        if len(self._prompts) > 32:
            self._prompts.popitem(last=False)
        return context

    def forward(
        self,
        *,
        points,
        alpha,
        motion,
        history,
        camera,
        references,
        reference_camera,
        context=None,
        text_kv=None,
        seed,
        steps,
        sampler,
    ):
        first = history is None
        encoder = self.dit.latent_encoder
        point_mask = None
        if encoder.point_cloud_patch_embedding.mask_patchify is not None:
            point_mask = pack_masks(
                alpha, motion if encoder.use_motion_mask else None, first, points
            )

        # The first window takes history noise from the same seeded draw as the output.
        generator = torch.Generator().manual_seed(seed)
        count = (
            2 if first and not self.null_history and self.dit.use_history_stream else 1
        )
        noise = torch.randn(
            (count, *points.shape[1:]), generator=generator, dtype=torch.float32
        ).to(points)
        x = noise[:1]
        history_mask = None
        if not self.dit.use_history_stream:
            history = None
        else:
            if first:
                history = (
                    noise[1:2, :, :3] if count == 2 else torch.zeros_like(x[:, :, :3])
                )
            if encoder.source_patch_embedding.mask_patchify is not None:
                channels = 512 if encoder.use_motion_mask else 256
                history_mask = history.new_zeros((1, channels, *history.shape[2:]))
                if not first:
                    history_mask[:, :256] = 1

        # Standalone callers may supply raw T5 features instead of the clip cache.
        if context is not None:
            text_kv = self.dit.prepare_text(context)
        window = self.dit.prepare_window(
            x,
            history,
            history_mask,
            points,
            point_mask,
            camera,
            references,
            reference_camera,
        )
        self.scheduler = FlowMatchScheduler(steps, sampler, seed)
        cache = {} if self.dit.history_cross_attn else None
        timesteps = self.scheduler.timesteps.to(points)
        for index, timestep in enumerate(timesteps):
            inputs = (x, timestep.reshape(1), text_kv, *window)
            if self.dit_graph is None:
                velocity = self.dit.denoise(*inputs, cache)
            else:
                velocity = self.dit_graph(*inputs, reuse_conditions=index > 0)
            x = self.scheduler.step(velocity, index, x)
        return x
