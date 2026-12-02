import runpy
import unittest
from pathlib import Path

import numpy as np
from scipy import signal

from pyfer import History, StateSpace, frespid, verify


class SweepRegressions(unittest.TestCase):
    def test_partial_window_matches_explicit_detrend_pad_and_periodogram(self):
        # The old implementation ignored a late transient outside the last full frame.
        u = np.zeros(117)
        u[-6:] = [2, -3, 4, -5, 6, -7]
        spectrum = frespid([u[:, None]], 0.1, 4.0)
        reference = np.pad(signal.detrend(u), (0, 3))
        _, psd = signal.welch(
            reference, fs=10, window="hann", nperseg=40, noverlap=20, detrend=False
        )
        np.testing.assert_allclose(spectrum.matrix[:, 0, 0].real, psd[1:], atol=1e-12)

    def test_delayed_ramp_and_step_with_feedthrough(self):
        # Scalar xdot=-4x+u. For u=1+t at t>=0 the exact state is
        # (1-exp(-4t))*3/16 + t/4. The derivative channel has feedthrough.
        t = np.arange(18) * 0.25
        model = StateSpace(
            [[-4]],
            [[1]],
            [[1], [0], [1], [1]],
            [[0], [0], [0], [0]],
            Tau=[[0.125], [0.125], [0.5], [12]],
            Hdot=[[0], [1], [0], [0]],
        )
        names = ["u", "x", "xdot", "integer", "outside"]
        data = History(0.25, names, np.column_stack([1 + t, np.zeros((len(t), 4))]))
        actual, _ = verify(model, data, ["u"], names[1:])

        def state(t):
            return 3 / 16 * (-np.expm1(-4 * t)) + t / 4

        s = np.maximum(t - 0.125, 0)
        expected = np.column_stack(
            [
                state(s),
                np.where(t >= 0.125, 1 + s - 4 * state(s), 0),
                state(np.maximum(t - 0.5, 0)),
                np.zeros_like(t),
            ]
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_nasa_sweeps(self):
        path = Path(__file__).resolve().parents[1] / "examples/nasa_sweeps/compare.py"
        results = runpy.run_path(str(path))["compare"]()
        long = results["long"]["vs_cifer"]
        self.assertEqual(long["points"], 78)
        self.assertLess(long["rms_db"], 0.15)
        self.assertLess(long["rms_phase_deg"], 0.8)
        short = results["short"]["single_4s_vs_nasa_periodogram"]
        self.assertEqual(short["points"], 23)
        self.assertLess(short["rms_db"], 0.6)
        self.assertLess(short["rms_phase_deg"], 1)
