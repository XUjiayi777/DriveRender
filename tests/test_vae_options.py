import argparse
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from driverender.assets import DEFAULT_LIGHT_VAE, WAN_VAE, default_wan_dir, model_assets
from driverender.cli import add_generation_options, dit_options, parse_generation_args
from driverender.models import wan_video_dit as wan


class GenerationOptionsTests(unittest.TestCase):
    def parse(self, *extra, model="1.3b"):
        parser = argparse.ArgumentParser()
        add_generation_options(parser)
        return parse_generation_args(parser, ["--model", model, "--steps", "2", *extra])

    def test_shared_wan_directory(self):
        shared = Path("checkpoints/Wan2.1")
        small = Path("checkpoints/Wan2.1-T2V-1.3B")
        large = Path("checkpoints/Wan2.1-T2V-14B")

        def add_files(folder):
            (folder / "google/umt5-xxl").mkdir(parents=True)
            for name in (
                "models_t5_umt5-xxl-enc-bf16.pth",
                "google/umt5-xxl/tokenizer_config.json",
                "google/umt5-xxl/spiece.model",
            ):
                (folder / name).touch()

        with TemporaryDirectory() as tmp, chdir(tmp):
            self.assertEqual(self.parse().wan_dir, shared)
            add_files(large)
            (large / WAN_VAE).touch()
            self.assertEqual(self.parse().wan_dir, large)
            add_files(small)
            (small / WAN_VAE).touch()
            self.assertEqual(self.parse().wan_dir, small)
            self.assertEqual(self.parse(model="14b").wan_dir, large)

            add_files(shared)
            self.assertEqual(self.parse().wan_dir, small)
            self.assertEqual(self.parse("--vae", "light").wan_dir, shared)
            (shared / WAN_VAE).touch()
            self.assertEqual(self.parse(model="14b").wan_dir, shared)
            self.assertEqual(self.parse().wan_dir, shared)
            override = self.parse("--wan-dir", "custom").wan_dir
            self.assertEqual(override, Path("custom"))
            with self.assertRaises(FileNotFoundError):
                model_assets(override)

    def test_defaults(self):
        args = self.parse()
        self.assertEqual(args.vae, "wan")
        self.assertEqual(args.attention_backend, "auto")
        self.assertTrue(all(dit_options(args).values()))
        args = self.parse(
            "--attention-backend",
            "sdpa",
            "--no-fused-rope",
            "--no-compile-dit",
            "--no-dit-cuda-graph",
            "--vae",
            "light-decoder",
        )
        self.assertEqual(args.vae, "light-decoder")
        self.assertFalse(any(dit_options(args).values()))

    def test_attention_priority(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda, "get_device_capability", return_value=(9, 0)
            ) as caps,
            patch.object(wan, "_probe_attention") as probe,
            patch.object(wan, "FLASH_ATTN_3_AVAILABLE", True),
            patch.object(wan, "FLASH_ATTN_2_AVAILABLE", True),
        ):
            self.assertEqual(wan.preferred_attention_backend(), "fa3")
            probe.side_effect = [RuntimeError("unsupported"), None]
            with self.assertWarnsRegex(UserWarning, "Skipping fa3"):
                self.assertEqual(wan.preferred_attention_backend(), "fa2")
            probe.side_effect = None
            caps.return_value = (8, 0)
            self.assertEqual(wan.preferred_attention_backend(), "fa2")
            with patch.object(wan, "FLASH_ATTN_2_AVAILABLE", False):
                self.assertEqual(wan.preferred_attention_backend(), "sdpa")

    @unittest.skipUnless(
        DEFAULT_LIGHT_VAE.is_file() and (default_wan_dir("1.3b") / WAN_VAE).is_file(),
        "requires local Wan 2.1 and LightVAE weights",
    )
    @torch.inference_mode()
    def test_split_stream_and_hybrid(self):
        from driverender.loading import load_vae

        path = default_wan_dir("1.3b") / WAN_VAE
        light = load_vae(None, "light").float().eval()
        hybrid = load_vae(path, "light-decoder").float().eval()
        self.assertEqual(hybrid.model.encoder.conv1.out_channels, 96)
        self.assertEqual(light.model.encoder.conv1.out_channels, 24)
        clip = torch.randn(1, 3, 9, 32, 32)
        latent = light.encode(clip)
        self.assertEqual(latent.shape, (1, 16, 3, 4, 4))
        decoded = light.model.decode(latent, light.scale)
        for vae in (light, hybrid):
            vae.clear_cache()
            first = vae.streaming_decode(latent[:, :, :2])
            rest = vae.streaming_decode(latent[:, :, 2:])
            self.assertEqual((first.shape[2], rest.shape[2]), (5, 4))
            torch.testing.assert_close(torch.cat((first, rest), 2), decoded)


class StreamingVAETests(unittest.TestCase):
    @torch.inference_mode()
    def test_history_reuses_storage_and_matches_full_convolution(self):
        from driverender.models.wan_video_vae import CausalConv3d, _cached_conv

        layer = CausalConv3d(3, 4, 3, padding=1)
        video = torch.randn(1, 3, 9, 6, 8)
        expected = layer(video)
        for sizes in [(1, 4, 4), (1,) * 9, (1, 1, 2, 4, 1)]:
            cache = [None]
            outputs = []
            addresses = []
            for chunk in video.split(sizes, 2):
                outputs.append(_cached_conv(layer, chunk, cache, [0]))
                addresses.append(cache[0].data_ptr())
            self.assertEqual(len(set(addresses[1:])), 1)
            torch.testing.assert_close(torch.cat(outputs, 2), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_graph_replay_across_windows_and_reset(self):
        from driverender.acceleration import configure_vae
        from driverender.models.wan_video_vae import WanVideoVAE

        vae = WanVideoVAE(dim=8).eval().cuda().bfloat16()
        clip = torch.randn(1, 3, 37, 32, 48, device="cuda", dtype=torch.bfloat16)

        def run():
            vae.clear_cache()
            a = vae.streaming_encode(clip[:, :, :17], include_head=True)
            b = vae.streaming_decode(a)
            c = vae.streaming_encode(clip[:, :, 17:])
            d = vae.streaming_decode(c[:, :, :2])
            return a, b, c, d

        for layout in (False, True):
            configure_vae(vae, cuda_graph=False, channels_last=layout)
            expected = run()
            configure_vae(vae, cuda_graph=True, channels_last=layout)
            for _ in range(2):
                actual = run()
                self.assertIsNotNone(vae.model._encode.graph)
                self.assertIsNotNone(vae.model._decode.graph)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
