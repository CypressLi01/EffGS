import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from config import parse_args


class TestOptions(unittest.TestCase):
    def test_scripts(self):
        for scene in ["building", "rubble"]:
            for extra, expected in [
                ([], "auto"),
                (["35000"], 35000),
                (["--iterations", "30000"], 30000),
            ]:
                cmd = (
                    [
                        "bash",
                        str(Path(__file__).resolve().parents[1] / "scripts" / (scene + ".sh")),
                        "input with spaces",
                    ]
                    + extra
                    + ["--dry-run"]
                )
                opts = json.loads(
                    subprocess.check_output(cmd, env=dict(os.environ, PYTHON=sys.executable))
                )
                self.assertEqual(opts["scene"], scene)
                self.assertTrue(opts["source_path"].endswith("input with spaces"))
                self.assertEqual(opts["iterations"], expected)
                self.assertEqual(opts["effgs_schedule_steps"], 30000)
                self.assertEqual(opts["effgs_auto_start"], 30000)
                self.assertEqual(opts["effgs_lambda_freq"], 0.1)
                self.assertEqual(opts["effgs_threshold_start"], 1)
                self.assertEqual(opts["effgs_threshold_end"], 1)
                self.assertEqual(opts["effgs_max_iter"], 0)

    def test_override(self):
        args = parse_args(
            [
                "-s",
                "sample",
                "--max_iter",
                "60000",
                "--effgs_gamma_strength",
                ".15",
                "--no-save-control",
            ]
        )
        self.assertEqual(args.effgs_gamma_strength, 0.15)
        self.assertFalse(args.effgs_save_control)
        self.assertEqual(args.effgs_max_iter, 60000)

    def test_invalid(self):
        for values in (
            ["--iterations", "0"],
            ["--iterations", "100", "--max_iter", "200"],
            ["--range_db", "nan"],
            ["--max_iter", "30000"],
            ["--effgs_lambda_freq", ".9"],
            ["--window", "2"],
            ["--check_every", "0"],
        ):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(["-s", "sample"] + values)
