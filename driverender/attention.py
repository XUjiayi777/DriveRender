"""Optional native attention kernels for the current Python and PyTorch build."""

import sys
from importlib import import_module
from pathlib import Path

import torch


def extension_dir(backend):
    """Keep binaries built by scripts/install.py separate across environments."""
    abi = f"{sys.implementation.cache_tag}-torch{torch.__version__}-cuda{torch.version.cuda}"
    return Path(__file__).resolve().parents[1] / ".envs" / "attention" / abi / backend


def _optional_import(backend, *names):
    # Prefer a normal installation. Temporarily expose just this build's directory
    # for upstream packages that import their native modules by absolute name.
    directory = extension_dir(backend)
    local = directory.is_dir()
    if local:
        sys.path.append(str(directory))
    try:
        for name in names:
            try:
                module = import_module(name)
            except (ImportError, OSError):
                continue
            if callable(getattr(module, "flash_attn_func", None)):
                return module
    finally:
        if local:
            sys.path.remove(str(directory))
    return None


flash_attn_interface = _optional_import(
    "fa3", "flash_attn_3.flash_attn_interface", "flash_attn_interface"
)
flash_attn = _optional_import("fa2", "flash_attn")
