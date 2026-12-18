"""Locate shared Wan files without importing the GPU inference stack."""

from pathlib import Path

DEFAULT_WAN_DIR = Path("checkpoints/Wan2.1")
DEFAULT_LIGHT_VAE = Path("checkpoints/lightvaew2_1.safetensors")
WAN_VAE = Path("Wan2.1_VAE.pth")
TEXT_ENCODER = Path("models_t5_umt5-xxl-enc-bf16.pth")
TOKENIZER = Path("google/umt5-xxl")


def _required_wan_files(vae_backend, use_text=True):
    if vae_backend != "light":
        yield WAN_VAE
    if use_text:
        yield TEXT_ENCODER
        yield TOKENIZER / "tokenizer_config.json"
        yield TOKENIZER / "spiece.model"


def default_wan_dir(model, vae_backend="wan"):
    """Prefer a complete shared download, then the matching legacy directory."""
    sizes = ("1.3B", "14B") if model == "1.3b" else ("14B", "1.3B")
    legacy = [DEFAULT_WAN_DIR.with_name(f"Wan2.1-T2V-{size}") for size in sizes]
    candidates = [DEFAULT_WAN_DIR, *legacy]
    for folder in candidates:
        if all((folder / name).is_file() for name in _required_wan_files(vae_backend)):
            return folder
    # Report missing files in the user's existing download, even if incomplete.
    return next((path for path in candidates if path.is_dir()), DEFAULT_WAN_DIR)


def model_assets(
    wan_dir, *, use_text=True, vae_backend="wan", light_vae_path=DEFAULT_LIGHT_VAE
):
    root = Path(wan_dir)
    if vae_backend not in ("wan", "light", "light-decoder"):
        raise ValueError(f"Unknown VAE backend: {vae_backend}")
    required = [root / name for name in _required_wan_files(vae_backend, use_text)]
    if vae_backend != "wan":
        required.append(Path(light_vae_path))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    return root / WAN_VAE, root / TEXT_ENCODER, root / TOKENIZER
