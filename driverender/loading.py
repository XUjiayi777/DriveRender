# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
from pathlib import Path

import torch
from safetensors.torch import load_file

from .assets import DEFAULT_LIGHT_VAE, model_assets
from .configs.model_configs import DIT_CONFIGS
from .models.wan_video_dit import WanModel, resolve_attention_backend
from .models.wan_video_vae import WanVideoVAE
from .pipelines.wan_video_driverender import DriveRenderPipeline


def _weights(path):
    if Path(path).suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if len(state) == 1:
        for key in ("state_dict", "module", "model_state"):
            if key in state:
                return state[key]
    return state


def load_vae(wan_path, backend="wan", light_path=DEFAULT_LIGHT_VAE):
    """LightVAE 2.1 retains Wan's latent scale and temporal layout at 1/4 width."""

    def load(path, dim):
        with torch.device("meta"):
            vae = WanVideoVAE(dim)
        vae.model.load_state_dict(_weights(path), strict=True, assign=True)
        return vae

    if backend == "wan":
        return load(wan_path, 96)
    if backend == "light":
        return load(light_path, 24)
    if backend != "light-decoder":
        raise ValueError(f"Unknown VAE backend: {backend}")
    vae = load(wan_path, 96)
    light = load(light_path, 24)
    # The post-quant convolution is part of the decoding path.
    vae.model.conv2 = light.model.conv2
    vae.model.decoder = light.model.decoder
    return vae


def student_config(state, model_size=None):
    patch = state.get("patch_embedding.weight")
    if patch is None or patch.ndim != 5:
        raise ValueError(
            "Expected a complete DriveRender student with patch_embedding.weight"
        )
    for size, config in DIT_CONFIGS.items():
        if config["dim"] == patch.shape[0]:
            if model_size is not None and size != model_size.lower():
                raise ValueError(
                    f"Checkpoint is {size}, but requested model is {model_size}"
                )
            return config
    raise ValueError(f"Unsupported denoiser width: {patch.shape[0]}")


def load_pipeline(
    checkpoint,
    wan_dir,
    config,
    device="cuda:0",
    attention_backend="auto",
    model_size=None,
    *,
    fused_rope=True,
    compile_dit=True,
    dit_cuda_graph=True,
    vae_backend=None,
    light_vae_path=DEFAULT_LIGHT_VAE,
    vae_cuda_graph=None,
    vae_channels_last=None,
    fixed_prompt=None,
    cache_dir=None,
):
    from .acceleration import configure_dit, configure_vae
    from .inference_cache import entry, fingerprint, read_tensor, write_tensor

    vae_backend = vae_backend or config.get("vae", {}).get("backend", "wan")
    dit_config = config["dit"]
    use_text = not dit_config.get("disable_text_cross_attn", False)
    vae_path, text_path, tokenizer_path = model_assets(
        wan_dir,
        use_text=use_text,
        vae_backend=vae_backend,
        light_vae_path=light_vae_path,
    )
    # Keep previous defaults for other callers, including Waymo shifts.
    if vae_cuda_graph is None:
        vae_cuda_graph = fixed_prompt is not None
    if vae_channels_last is None:
        vae_channels_last = fixed_prompt is not None
    cache_enabled = cache_dir is not None and fixed_prompt is not None
    context = None
    if cache_enabled and use_text:
        prompt_path = entry(
            cache_dir,
            "prompt",
            fixed_prompt,
            fingerprint(text_path),
            [fingerprint(p) for p in sorted(tokenizer_path.iterdir()) if p.is_file()],
        )
        context = read_tensor(prompt_path, (1, 512, 4096))
    load_text = use_text and context is None
    if load_text:
        from .models.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder

    backend = resolve_attention_backend(attention_backend, device)
    state = _weights(checkpoint)
    # Allocate parameters only once, from the checkpoint.
    with torch.device("meta"):
        dit = WanModel(
            **student_config(state, model_size),
            config=dit_config,
            attention_backend=backend,
        )
        text_encoder = WanTextEncoder() if load_text else None

    dit.load_state_dict(state, strict=True, assign=True)
    del state
    vae = load_vae(vae_path, vae_backend, light_vae_path)
    tokenizer = None
    if load_text:
        text_encoder.load_state_dict(_weights(text_path), strict=True, assign=True)
        tokenizer = HuggingfaceTokenizer(tokenizer_path)

    pipe = DriveRenderPipeline(
        dit,
        vae,
        text_encoder,
        tokenizer,
        null_history=config.get("inference", {}).get("null_history", False),
    )
    pipe.attention_backend = backend
    print(
        f"DriveRender attention={pipe.attention_backend} fused_rope={fused_rope} compile_dit={compile_dit} dit_cuda_graph={dit_cuda_graph} "
        f"vae={vae_backend} vae_cuda_graph={vae_cuda_graph} vae_channels_last={vae_channels_last}",
        flush=True,
    )
    pipe.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    if cache_enabled:
        if use_text:
            if context is None:
                with torch.inference_mode():
                    context = pipe.encode_prompt(fixed_prompt).cpu()
                write_tensor(prompt_path, context)
            pipe._prompts[fixed_prompt] = context
            pipe.text_encoder = pipe.tokenizer = None
            del text_encoder, tokenizer
        encoder = light_vae_path if vae_backend == "light" else vae_path
        pipe.point_cache = (cache_dir, (fingerprint(encoder), vae_channels_last))
    configure_vae(vae, cuda_graph=vae_cuda_graph, channels_last=vae_channels_last)
    configure_dit(
        pipe,
        fused_rope=fused_rope,
        compile_dit=compile_dit,
        dit_cuda_graph=dit_cuda_graph,
    )
    return pipe
