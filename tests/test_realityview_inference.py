import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from realityview.inference import main


class PreparedInputTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        config = root / "examples.yaml"
        config.write_text('prepared_inputs:\n  "161": av2/161\n  "000": nuscenes/000\n')
        self.scene = root / "nuscenes/000"
        self.scene.mkdir(parents=True)
        (root / "av2/161").mkdir(parents=True)
        self.args = ["--config", str(config), "--model", "1.3b", "--steps", "2"]

    def cases(self, *options):
        with patch("realityview.inference.run_cases") as run:
            main([*self.args, *options])
            return run.call_args.args[2]

    def test_included_preview(self):
        with redirect_stdout(io.StringIO()) as log:
            main(["--example", "--model", "1.3b", "--steps", "2", "--dry-run"])
        self.assertIn("argoverse2_161_preview: 17 frames", log.getvalue())

    def test_yaml_matches_explicit_directory(self):
        selected = self.cases("--scene", "000")
        self.assertEqual(selected, self.cases("--input-dir", str(self.scene)))
        self.assertEqual(selected[0]["input_dir"], self.scene.resolve())
        self.assertEqual([c["id"] for c in self.cases()], ["av2_161", "nuscenes_000"])

    def test_invalid_scene_and_fixed_camera(self):
        for options in (
            ("--scene", "999"),
            ("--trajectory", "follow"),
            ("--example", "--trajectory", "follow"),
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.cases(*options)
