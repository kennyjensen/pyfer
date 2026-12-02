import os
import runpy
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    os.environ.get("PYFER_P1_DATA"),
    "set PYFER_P1_DATA to the two pinned MAT records",
)
class PublicP1Comparison(unittest.TestCase):
    def test_original_vehicle_data_and_cifer_report(self):
        example = (
            Path(__file__).resolve().parents[1] / "examples/stanford_p1/compare.py"
        )
        benchmark = runpy.run_path(str(example))
        data = Path(os.environ["PYFER_P1_DATA"])
        benchmark["load_data"](data, False)
        with tempfile.TemporaryDirectory() as tmp:
            result = benchmark["compare"](data, Path(tmp))
            import numpy as np

            from pyfer import getfr

            w, _, phase, *_ = getfr("P1_COM_ABCDE_del_beta", directory=tmp)
            local = (w >= 9.10) & (w <= 9.20)
            self.assertTrue(local.any())
            self.assertLess(np.max(phase[local]), 45.0)
        self.assertEqual(len(result["figure6_errors"]), 5)
        for channel, stats in result["figure6_errors"].items():
            with self.subTest(channel=channel):
                self.assertEqual(stats["points"], 6)
                self.assertLess(stats["rms_coherence"], 0.09)
                self.assertLess(stats["rms_db"], 2.0)
                self.assertLess(stats["rms_phase_deg"], 6.0)
        self.assertEqual(result["derivid"]["rank"], 11)
        self.assertEqual(result["verify"]["samples"], 575)
        self.assertLess(result["verify"]["tic"], 0.15)
        self.assertLess(result["verify"]["jrms"], 2.6)
