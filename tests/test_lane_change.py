import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from driverender.cli import EXAMPLES_DIR, main


class LaneChangeTests(unittest.TestCase):
    def select(self, *options):
        with patch("driverender.cli.run_cases") as run:
            main(["--model", "1.3b", "--steps", "2", *options])
            return run.call_args.args[2]

    def test_signed_offsets(self):
        for shift, count in [(-3, 5), (3, 1), (-4, 2), (4, 3)]:
            with self.subTest(shift=shift):
                cases = self.select("--shift-m", str(shift))
                self.assertEqual(len(cases), count)
                self.assertEqual({c["shift_m"] for c in cases}, {shift})

    def test_scene_filter_and_explicit_manifest(self):
        cases = self.select("--shift-m", "+4", "--scene", "139")
        self.assertEqual([c["scene"] for c in cases], ["139"])
        cases = self.select(
            "--cases", str(EXAMPLES_DIR / "shift_3m.json"), "--scene", "001", "074"
        )
        self.assertEqual({c["shift_m"] for c in cases}, {-3, 3})

    def test_wrong_direction_lists_valid_scenes(self):
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            self.select("--shift-m", "3", "--scene", "001")
        self.assertIn("074", error.getvalue())
