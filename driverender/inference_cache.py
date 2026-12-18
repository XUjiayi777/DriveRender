"""Local, disposable caches for RealityView's fixed prompt and causal VAE."""

import hashlib
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file


def fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def entry(root, kind, *inputs):
    key = json.dumps(["v1-bf16", torch.__version__, *inputs]).encode()
    return Path(root) / kind / (hashlib.sha256(key).hexdigest() + ".safetensors")


def _checksum(tensor):
    return hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()


def read_tensor(path, shape):
    try:
        fields = load_file(path)
        tensor = next(iter(fields.values()))
        if (
            tensor.shape == shape
            and tensor.dtype == torch.bfloat16
            and _checksum(tensor) in fields
        ):
            print(f"Reusing {path.parent.name} cache", flush=True)
            return tensor
    except FileNotFoundError:
        return None
    except (OSError, SafetensorError, StopIteration, ValueError):
        pass
    warnings.warn(f"Ignoring invalid inference cache {path}", stacklevel=2)
    return None


def write_tensor(path, tensor):
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            dest = Path(tmp) / path.name
            tensor = tensor.detach().cpu().contiguous()
            save_file({_checksum(tensor): tensor}, dest)
            dest.replace(path)
    except (OSError, SafetensorError) as error:
        warnings.warn(f"Could not cache {path}: {error}", stacklevel=2)


class PointCache:
    """Cache whole clips only. A partial hit would lose causal encoder state."""

    def __init__(self, settings, paths, windows):
        self.root, self.encoder = settings
        self.paths = paths
        self.windows = windows
        self.path = self._path()
        self.latents = (
            read_tensor(self.path, (1, 16, windows[-1][1], 60, 104))
            if self.path is not None
            else None
        )
        self.chunks = []

    def _path(self):
        try:
            inputs = [fingerprint(path) for path in self.paths]
        except OSError:
            # Live projections may not exist until their window is published.
            return None
        return entry(self.root, "points", self.encoder, self.windows, inputs)

    def finish(self):
        if self.latents is not None:
            return
        path = self._path()
        if path is not None and (self.path is None or self.path == path):
            write_tensor(path, torch.cat(self.chunks, dim=2))
