# Adapted for DriveRender inference from DiffSynth-Studio (Apache-2.0).
from pathlib import Path

import torch
from safetensors.torch import load_file

from .configs.model_configs import DIT_CONFIGS
from .models.wan_video_dit import WanModel, set_attention_backend
from .models.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from .models.wan_video_vae import WanVideoVAE
from .pipelines.wan_video_driverender import DriveRenderPipeline


def model_assets(wan_dir, *, use_text=True):
    root = Path(wan_dir)
    vae = root / "Wan2.1_VAE.pth"
    text = root / "models_t5_umt5-xxl-enc-bf16.pth"
    tokenizer = root / "google/umt5-xxl"
    required = [vae]
    if use_text:
        required.extend(
            (text, tokenizer / "tokenizer_config.json", tokenizer / "spiece.model")
        )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    return vae, text, tokenizer


def _weights(path):
    if Path(path).suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if len(state) == 1:
        for key in ("state_dict", "module", "model_state"):
            if key in state:
                return state[key]
    return state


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
    attention_backend="sdpa",
    model_size=None,
):
    if config.get("vae", {}).get("backend", "wan") != "wan":
        raise ValueError("DriveRender requires the Wan VAE")
    dit_config = config["dit"]
    use_text = not dit_config.get("disable_text_cross_attn", False)
    vae_path, text_path, tokenizer_path = model_assets(wan_dir, use_text=use_text)
    set_attention_backend(attention_backend)
    state = _weights(checkpoint)
    # Allocate parameters only once, from the checkpoint. RoPE and VAE scales live on CPU.
    with torch.device("meta"):
        dit = WanModel(**student_config(state, model_size), config=dit_config)
        vae = WanVideoVAE()
        text_encoder = WanTextEncoder() if use_text else None

    dit.load_state_dict(state, strict=True, assign=True)
    del state
    vae.model.load_state_dict(_weights(vae_path), strict=True, assign=True)
    tokenizer = None
    if use_text:
        text_encoder.load_state_dict(_weights(text_path), strict=True, assign=True)
        tokenizer = HuggingfaceTokenizer(tokenizer_path)

    pipe = DriveRenderPipeline(
        dit,
        vae,
        text_encoder,
        tokenizer,
        null_history=config.get("inference", {}).get("null_history", False),
    )
    return pipe.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
