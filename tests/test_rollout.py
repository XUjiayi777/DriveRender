import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from driverender.models.wan_video_vae import CausalConv3d
from driverender.rollout import generate_windows, prepared_window, window_plan


class RolloutTests(unittest.TestCase):
    def test_prepared_window_pads_only_the_tail(self):
        frames = np.arange(19)
        sample = dict(
            point_cloud_video=frames,
            point_cloud_alpha_mask=frames + 10,
            point_cloud_motion_mask=frames + 20,
            target_intrinsics=frames + 30,
            target_cam_c2w=frames + 40,
        )
        first = prepared_window(sample, 0, 17)
        tail = prepared_window(sample, 17, 21)
        for original, prefix, padded in zip(sample.values(), first, tail):
            np.testing.assert_array_equal(prefix, original[:17])
            np.testing.assert_array_equal(padded, original[[17, 18, 18, 18]])
            self.assertEqual(len(original), 19)
        self.assertTrue(np.shares_memory(first[1], sample["point_cloud_alpha_mask"]))

    def test_causal_padding(self):
        layer = CausalConv3d(2, 3, 3, padding=1)
        x = torch.randn(1, 2, 3, 6, 8)
        for length in range(3):
            prior = torch.randn(1, 2, length, 6, 8)
            padded = F.pad(torch.cat((prior, x), dim=2), (1, 1, 1, 1, 2 - length, 0))
            expected = F.conv3d(padded, layer.weight, layer.bias)
            torch.testing.assert_close(layer(x, prior if length else None), expected)

    @patch("driverender.rollout.camera_tokens", return_value=None)
    def test_decode_only_visible_groups(self, camera):
        class Pipe:
            device = "cpu"
            torch_dtype = torch.float32
            scheduler = SimpleNamespace(timesteps=torch.tensor([1]))

            def __init__(self):
                self.groups = []
                self.vae = self

            def clear_cache(self):
                pass

            def streaming_encode(self, rgb, include_head):
                groups = (rgb.shape[2] + 3 * include_head) // 4
                return torch.ones(1, 3, groups, 2, 2)

            def __call__(self, *, points, **kwargs):
                return points

            def streaming_decode(self, z):
                n = 4 * z.shape[2] - (0 if self.groups else 3)
                self.groups.append(z.shape[2])
                return torch.ones(1, 3, n, 2, 2)

        def source(start, end):
            requests.append((start, end))
            count = end - start
            return (
                np.zeros((count, 2, 2, 3), dtype=np.uint8),
                None,
                None,
                np.zeros(count),
                np.zeros(count),
            )

        for count, expected in [
            (1, [1]),
            (17, [5]),
            (18, [5, 1]),
            (21, [5, 1]),
            (22, [5, 2]),
            (37, [5, 5]),
            (80, [5, 5, 5, 5, 1]),
        ]:
            with self.subTest(count=count):
                pipe = Pipe()
                frames = []
                writer = SimpleNamespace(append_data=frames.append)
                windows = window_plan(count, pad_last_window=True)
                requests = []
                report = generate_windows(
                    pipe,
                    count,
                    windows,
                    source,
                    None,
                    2,
                    "euler",
                    0,
                    writer,
                    prefetch=True,
                )
                self.assertEqual(requests, [w[2:] for w in windows])
                self.assertEqual(pipe.groups, expected)
                self.assertEqual(len(frames), count)
                self.assertEqual(report["padded_input_frames"], windows[-1][3] - count)
