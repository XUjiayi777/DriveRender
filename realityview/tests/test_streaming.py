"""CPU regressions for RealityView streaming schedules and cache replay."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np

from driverender.cli import parse_generation_args
from realityview.streaming.__main__ import build_parser, main
from realityview.streaming.cache import read_window, write_window
from realityview.streaming.pipeline import ProjectedWindows, window_source


class StreamingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = [
            "--config",
            str(Path(__file__).resolve().parents[1] / "config/argoverse2.yaml"),
            "--scene",
            "161",
            "--model",
            "1.3b",
            "--steps",
            "2",
            "--num-frames",
            "38",
            "--cache-dir",
            str(self.root / "cache"),
            "--output",
            str(self.root / "out"),
        ]
        self.log = io.StringIO()
        self.enterContext(redirect_stdout(self.log))
        self.enterContext(redirect_stderr(self.log))

    def plan(self, *extra):
        with patch("realityview.streaming.pipeline.run") as run:
            main([*self.args, *extra])
        return run.call_args.args[2]

    def test_steps_are_required_even_with_a_known_checkpoint(self):
        for selection in (
            ["--model", "1.3b"],
            ["--model", "14b"],
            ["--checkpoint", "1.3b_2step.safetensors"],
        ):
            with (
                self.subTest(selection=selection),
                self.assertRaises(SystemExit) as error,
            ):
                main(["--scene", "161", *selection, "--dry-run"])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--steps", self.log.getvalue().splitlines()[-1])

    def test_explicit_checkpoints(self):
        for model, steps, expected in (
            ("1.3b", "2", "1.3b_2step.safetensors"),
            ("1.3b", "4", "1.3b_4step.safetensors"),
            ("14b", "1", "14b_1step.safetensors"),
            ("14b", "2", "14b_2step.safetensors"),
            ("14b", "4", "14b_4step.safetensors"),
        ):
            with self.subTest(model=model, steps=steps):
                args = parse_generation_args(
                    build_parser(),
                    ["--scene", "161", "--model", model, "--steps", steps],
                )
                self.assertEqual(args.checkpoint.name, expected)

    def test_follow_and_orbit_use_distinct_projections(self):
        follow = self.plan("--trajectory", "follow")
        orbit = self.plan("--trajectory", "orbit")
        self.assertIn("follow_f38_", follow.output.parent.name)
        self.assertNotEqual(follow.folder, orbit.folder)
        self.assertEqual(follow.windows, orbit.windows)

    def test_dry_run_reports_missing_windows_without_creating_files(self):
        main([*self.args, "--dry-run"])
        self.assertIn("Projection cache 0/3", self.log.getvalue())
        self.assertIn("[37,38) pad=19", self.log.getvalue())
        self.assertFalse(list(self.root.iterdir()))
        with self.assertRaises(SystemExit) as error:
            main([*self.args, "--cache-only", "--dry-run"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("000000-000017.npz", self.log.getvalue())

    def test_cache_ranges_exclude_padding_and_share_av2_aliases(self):
        plan = self.plan()
        self.assertIn("argoverse2/161/", str(plan.output))
        self.assertEqual(plan.projections[37].path.name, "000037-000038.npz")
        uuid = plan.folder.parent.name
        self.assertNotEqual(uuid, "161")
        replay = self.plan("--scene", uuid, "--sampler", "dmd", "--seed", "1")
        self.assertEqual(plan.projections, replay.projections)
        self.assertEqual((plan.windows[-1][3], replay.windows[-1][3]), (57, 41))

    def test_only_missing_windows_wait_for_worker(self):
        plan = self.plan()
        plan.folder.mkdir(parents=True)
        for start in (0, 37):
            plan.projections[start].path.touch()
        resumed = self.plan()
        self.assertEqual(list(resumed.missing), [17])
        queue = Mock()
        queue.get.return_value = 17
        source = ProjectedWindows(resumed, monotonic(), queue, Mock())
        with patch("realityview.streaming.pipeline.read_window") as read:
            for _, _, start, end in resumed.windows:
                source(start, end)
            self.assertEqual(read.call_count, 3)
        queue.get.assert_called_once()

    def test_projector_preserves_only_visible_vehicle_pixels(self):
        from realityview.render import composite
        from realityview.streaming.reconstruction import Projector

        # The first pixel sees the car, the second has a nearer obstacle,
        # and the third sees the road outside the vehicle silhouette.
        rgb = np.zeros((1, 3, 3), np.uint8)
        covered = np.ones((1, 3), bool)
        points = (rgb, np.array([[9, 2, 9]]), covered, ~covered)
        vehicle = (rgb, np.array([[1, 1, 0]]), np.full((1, 3), 5), ~covered)
        poses = np.eye(4)[None]
        with patch("realityview.streaming.reconstruction.projection_stream") as stream:
            stream.return_value = (
                poses,
                np.ones((1, 4)),
                lambda t: composite(points, vehicle),
            )
            projector = Projector({}, (None, None, poses, None, [{}]))
        _, alpha, motion = projector.project(0, {})
        np.testing.assert_array_equal(alpha, covered)
        np.testing.assert_array_equal(motion, [[True, False, False]])

    def test_cache_rejects_missing_or_uncovered_motion(self):
        path = self.root / "invalid.npz"
        fields = dict(
            rgb=np.zeros((1, 480, 832, 3), np.uint8),
            alpha=np.zeros(480 * 832 // 8, np.uint8),
            intrinsics=np.ones((1, 4)),
            poses=np.eye(4)[None],
        )
        np.savez(path, **fields)
        with self.assertRaisesRegex(ValueError, "Invalid projection cache"):
            read_window(path, 0, 1, 1)
        np.savez(path, **fields, dynamic=np.ones_like(fields["alpha"]))
        with self.assertRaisesRegex(ValueError, "outside projection coverage"):
            read_window(path, 0, 1, 1)

    def test_replay_pads_last_frame_without_a_worker(self):
        plan = self.plan()
        plan.folder.mkdir(parents=True)
        for start in (0, 17):
            plan.projections[start].path.touch()
        rgb = np.full((480, 832, 3), 42, dtype=np.uint8)
        alpha = np.eye(480, 832, dtype=bool)
        ego = alpha.copy()
        ego[:240] = False
        write_window(
            plan.projections[37].path,
            [(rgb, alpha, ego)],
            np.ones((1, 4)),
            np.eye(4)[None],
        )
        replay = self.plan("--cache-only")
        with window_source(None, None, replay, monotonic()) as source:
            frames, coverage, motion, intr, poses = source(37, 57)
        self.assertEqual(len(frames), 20)
        np.testing.assert_array_equal(frames[-1], rgb)
        np.testing.assert_array_equal(coverage[-1], alpha)
        np.testing.assert_array_equal(motion, np.broadcast_to(ego, (20, 480, 832)))
        self.assertEqual(intr.shape, (20, 4))
        self.assertEqual(poses.shape, (20, 4, 4))
