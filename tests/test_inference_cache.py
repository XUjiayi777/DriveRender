import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from driverender.inference_cache import (
    PointCache,
    entry,
    fingerprint,
    read_tensor,
    write_tensor,
)
from driverender.rollout import window_plan


class InferenceCacheTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_prompt_identity_and_corruption(self):
        model = self.root / "model"
        model.write_bytes(b"initial")

        def prompt(text):
            return entry(self.root, "prompt", text, fingerprint(model))

        path = prompt("sedan")
        x = torch.randn(1, 2, 3, dtype=torch.bfloat16)
        write_tensor(path, x)
        self.assertTrue(torch.equal(read_tensor(path, x.shape), x))
        self.assertNotEqual(path, prompt("truck"))
        model.write_bytes(b"replacement")
        self.assertNotEqual(path, prompt("sedan"))
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertWarns(UserWarning):
            self.assertIsNone(read_tensor(path, x.shape))
        path.write_bytes(b"partial")
        with self.assertWarns(UserWarning):
            self.assertIsNone(read_tensor(path, x.shape))

    def test_live_publication_and_causal_invalidation(self):
        paths = [self.root / "head", self.root / "tail"]
        windows = window_plan(18, pad_last_window=True)

        def open_cache(encoder="wan"):
            return PointCache((self.root, encoder), paths, windows)

        cache = open_cache()
        self.assertIsNone(cache.latents)
        for i, path in enumerate(paths):
            path.touch()
            cache.chunks.append(
                torch.full((1, 16, 5, 60, 104), i, dtype=torch.bfloat16)
            )
        cache.finish()
        hit = open_cache()
        self.assertTrue(torch.equal(hit.latents, torch.cat(cache.chunks, dim=2)))
        self.assertIsNone(open_cache("light").latents)
        self.assertIsNone(
            PointCache((self.root, "wan"), paths, window_plan(18)).latents
        )
        paths.reverse()
        self.assertIsNone(open_cache().latents)
        paths.reverse()
        paths[0].write_bytes(b"changed")
        self.assertIsNone(open_cache().latents)

    def test_read_only_cache_does_not_block_generation(self):
        root = self.root / "file"
        root.touch()
        path = entry(root, "prompt", "sedan")
        with self.assertWarns(UserWarning):
            write_tensor(path, torch.zeros(1, dtype=torch.bfloat16))
