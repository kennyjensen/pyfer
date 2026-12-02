import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import savemat

from pyfer import (
    History,
    Observation,
    StateSpace,
    composite,
    derivid,
    frespid,
    getfr,
    load_observation,
    misosa,
    navfit,
    read_history,
    read_type1,
    run,
    verify,
    writefr,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "xv15"


class Analysis(unittest.TestCase):
    def test_conditional_transfer(self):
        rng = np.random.default_rng(300)
        u = rng.normal(size=12000)
        v = 0.8 * u + 0.6 * rng.normal(size=u.size)
        # Nonzero phase makes the test sensitive to cross-spectrum orientation.
        y = 1.5 * np.roll(u, 3) - 0.9 * v + 0.02 * rng.normal(size=u.size)
        data = np.column_stack([u, v, y])
        responses = []
        for window in [2.0, 4.0]:
            spectrum = frespid([data], 0.01, window, band=(2, 90), points=45)
            responses.append(misosa(spectrum, 0, 2, [1]))
        combined = composite(responses)
        expected = 1.5 * np.exp(-0.03j * combined.omega)
        np.testing.assert_allclose(combined.transfer, expected, atol=0.035)
        self.assertGreater(np.min(combined.coherence), 0.97)
        self.assertGreater(
            np.median(abs(misosa(spectrum, 0, 2).transfer - expected)), 0.6
        )

    def test_fft_and_zoom_and_rank_loss(self):
        rng = np.random.default_rng(3)
        u = rng.normal(size=1000)
        data = np.column_stack([u, u, 2 * u])
        fft = frespid([data], 0.02, 2)
        zoom = frespid(
            [data], 0.02, 2, band=(fft.omega[0], fft.omega[-1]), points=len(fft.omega)
        )
        np.testing.assert_allclose(fft.matrix, zoom.matrix, atol=1e-10)
        self.assertTrue(np.isnan(misosa(fft, 0, 2, [1]).transfer).all())
        np.testing.assert_allclose(misosa(fft, 0, 0).transfer, 1.0)
        _freq, psd = signal.welch(
            signal.detrend(u), fs=50, window="hann", nperseg=100, detrend=False
        )
        np.testing.assert_allclose(fft.matrix[:, 0, 0].real, psd[1:])

    def test_model_fits_and_verify(self):
        w = np.geomspace(0.1, 12, 64)

        def model(p):
            return StateSpace(
                [[-p[0], 0], [0, -2]],
                [[1], [1]],
                [[1, p[1]], [0, p[1]]],
                [[0], [0.1]],
                M=[[2, 0], [0, 1]],
                Tau=[[0.04], [0.09]],
            )

        true = [1.8, 0.6]
        h = model(true).frequency(w)
        obs = [Observation(w, h[:, j, 0], 1.0, j, 0) for j in range(2)]
        fit = derivid(model, obs, [1, 0.8])
        np.testing.assert_allclose(fit.x, true, atol=1e-6)
        tf = navfit(
            Observation(w, 2 / (1j * w + 3) * np.exp(-0.07j * w), 1), [1], [1, 1]
        )
        np.testing.assert_allclose(
            [tf["numerator"][0], tf["denominator"][1], tf["delay"]],
            [2, 3, 0.07],
            atol=1e-6,
        )
        t = np.arange(0, 5, 0.02)
        data = np.column_stack(
            [np.ones_like(t), 2 * (1 - np.exp(-np.maximum(t - 0.04, 0)))]
        )
        _, rms = verify(
            StateSpace([[-1]], [[2]], [[1]], [[0]], Tau=[[0.04]]),
            History(0.02, ["u", "y"], data),
            ["u"],
            ["y"],
        )
        self.assertLess(rms[0], 1e-10)

    def test_exchange_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for endian in "<>":
                path = root / "type1"
                path.write_bytes(
                    b"".join(
                        struct.pack(endian + "ifi", 4, float(i), 4) for i in range(3)
                    )
                )
                np.testing.assert_array_equal(read_type1(path), [0, 1, 2])
            f = root / "sample.ct"
            f.write_text("flight 150\n\ncomment\ntime, Y\n0,1D+0\n0.2,2\n0.4,3\n")
            self.assertAlmostEqual(read_history(f, "CTDIF").dt, 0.2)
            f = root / "sample.mat"
            savemat(f, {"time": [0, 0.2, 0.4], "Y": [1, 2, 3]})
            np.testing.assert_allclose(
                read_history(f, "MAT").channels(["Y"]).ravel(), [1, 2, 3]
            )
            writefr(
                "CASE_NAV_ABCDE_U_Y",
                [1, 2],
                [0, 6.020599913],
                [-90, 0],
                [1, 1],
                directory=root,
            )
            values = getfr("CASE_NAV_ABCDE_U_Y", directory=root)
            np.testing.assert_allclose(values[7] + 1j * values[8], [-1j, 2], atol=1e-8)

    def test_xv15_flight_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "xv15"
            shutil.copytree(EXAMPLES, root, ignore=shutil.ignore_patterns("results"))
            case = root / "hover.json"
            fitted = json.loads(run("NAVFIT", case)[0].read_text())
            reference_gain = 0.619  # NASA TM-89428 Eq. 4.2
            self.assertLess(abs(fitted["numerator"][0] / reference_gain - 1), 0.05)
            self.assertLess(abs(fitted["denominator"][1] - 0.102), 0.025)
            self.assertLess(abs(fitted["delay"] - 0.021), 0.025)
            state = json.loads(run("DERIVID", case)[0].read_text())
            self.assertAlmostEqual(
                state["parameters"]["Ndr"], fitted["numerator"][0], places=4
            )
            rms = json.loads(run("VERIFY", case)[0].read_text())["rmse"][0]
            self.assertLess(rms, 4.0)
            case = root / "roll.json"
            run("FRESPID", case)
            (path,) = run("COMPOSITE", case)
            obs = load_observation(path)
            # Independent landmarks from the solid flight-data curve, Fig. 4.8.
            w = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
            ref_db = [3.5, 8.5, 12.0, 12.0, 12.0, 11.5, 10.0]
            ref_deg = [-169, -169, -146, -109, -99, -77, -71]
            db = np.interp(w, obs.omega, 20 * np.log10(abs(obs.transfer)))
            deg = np.interp(w, obs.omega, np.angle(obs.transfer, deg=True))
            self.assertLess(np.max(abs(db - ref_db)), 3.0)
            self.assertLess(np.max(abs(deg - ref_deg)), 12.0)

    def test_training_case_entry_points_with_generated_type1(self):
        # Validate the complete manifest and its channel scaling with a generated
        # fixture. These numbers are independent of the historic flight records.
        rng = np.random.default_rng(29)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = json.loads((EXAMPLES / "XVLATSWP.json").read_text())
            case.update(windows=[5, 3], points=20, band=[1, 8], window_options=[{}, {}])
            for src in case["records"]:
                src["path"] = "."
                event = src["event"]
                folder = root / "F150" / f"E{event}"
                folder.mkdir(parents=True)
                u, v = rng.normal(size=(2, 5000))
                for n, x in zip(
                    ["D645", "D284", "V012", "V014", "A300", "VDOT"],
                    [u, v, (2 * u + v) / 0.0175, v / 0.0175, u / 32.174, v],
                ):
                    blocks = np.empty(
                        len(x), dtype=[("s", "<i4"), ("v", "<f4"), ("e", "<i4")]
                    )
                    blocks["s"], blocks["v"], blocks["e"] = 4, x, 4
                    blocks.tofile(folder / f"{n}E{event}.150")
            path = root / "case.json"
            path.write_text(json.dumps(case))
            self.assertEqual(len(run("FRESPID", path)), 18)
            self.assertEqual(len(run("MISOSA", path)), 16)
            files = run("COMPOSITE", path)
            self.assertEqual(len(files), 8)
            h = load_observation(root / "results/XVLATSWP_COM_AB000_AIL_P.txt")
            np.testing.assert_allclose(h.transfer, 2, atol=0.001)

    def test_legacy_save_open_run_and_case_names(self):
        from pyfer import legacy

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(14)
            u, v = rng.normal(size=(2, 2000))
            np.savetxt(
                root / "in.ct",
                np.column_stack([u, v, 2 * u + v]),
                header=".01\nU V Y",
                comments="",
            )
            f = legacy.frespid()
            f.update(
                casename="CASE",
                caseout="RAW",
                controls=["U", "V"],
                outputs=["Y"],
                source=5,
                thfile=["in.ct"],
                winlen=[3, 4],
                winon=["*", "*"],
                minfft=[2, 3],
                maxfft=[22, 20],
                winoutpt=[21, 17],
            )
            legacy.frespid(f, 2, directory=root)
            self.assertEqual(
                legacy.frespid("CASE", 1, directory=root)["caseout"], "RAW"
            )
            legacy.frespid("CASE", 3, directory=root)
            m = legacy.misosa()
            m.update(
                casename="M",
                casein="RAW",
                caseout="PART",
                controls=["U"],
                outputs=["Y"],
            )
            legacy.misosa(m, 3, directory=root)
            c = legacy.composite()
            c.update(
                casename="C",
                casein="PART",
                caseout="FINAL",
                inpgm="MIS",
                controls=["U"],
                outputs=["Y"],
            )
            legacy.composite(c, 3, "winon", ["", "*"], directory=root)
            obs = load_observation(root / "results/FINAL_COM_0B000_U_Y.txt")
            np.testing.assert_allclose(obs.transfer, 2, atol=1e-8)

    def test_derivative_observer_and_bias_verification(self):
        from pyfer.model import verify_biases

        t = np.arange(0, 4, 0.02)
        w = np.geomspace(0.1, 5, 20)
        model = StateSpace([[-1]], [[1]], [[2]], [[0]], Hdot=[[1]])
        np.testing.assert_allclose(
            model.frequency(w).ravel(), (2 + 1j * w) / (1 + 1j * w)
        )
        y = 2 - np.exp(-t) + 0.7 + 0.3 * np.exp(-t)
        history = History(0.02, ["U", "Y"], np.column_stack([np.ones_like(t), y]))
        _, rmse, params = verify_biases(
            model, history, ["U"], ["Y"], initial_states=[0], output_biases=[0]
        )
        self.assertLess(rmse[0], 1e-10)
        np.testing.assert_allclose(
            [params["x0[0]"], params["output_bias[0]"]], [0.3, 0.7]
        )

    def test_response_utilities(self):
        from pyfer.utilities import arithmetic, margins, rms

        w = np.array([1.0, 2.0, 4.0])
        h = np.array([2, 1, 0.5]) * np.exp(1j * np.deg2rad([-100, -135, -200]))
        result = margins(w, h)
        np.testing.assert_allclose(result["phase_margins_deg"], [[2.0, 45.0]])
        self.assertEqual(len(result["gain_margins_db"]), 1)
        ms, root_ms = rms(2 * np.pi * w, np.full(3, 2.0))
        self.assertAlmostEqual(ms, 6)
        self.assertAlmostEqual(root_ms, np.sqrt(6))
        with tempfile.TemporaryDirectory() as tmp:
            writefr("A", w, 20 * np.log10(abs(h)), np.angle(h, deg=True), directory=tmp)
            arithmetic("A", "/", "A", "B", directory=tmp)
            np.testing.assert_allclose(
                load_observation(Path(tmp) / "B.txt").transfer, 1.0
            )

    def test_numbered_menu_creates_and_runs_case(self):
        import contextlib
        import io
        from unittest.mock import patch

        from pyfer.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(EXAMPLES / "roll_sweep.ct", root / "roll.ct")
            # Menu option 1, a new case, one Type 5 event, two Hann windows.
            responses = [
                "1",
                str(root / "ROLL.json"),
                "",
                "NAIL",
                "P",
                "",
                "",
                "roll.ct",
                "",
                "",
                "40 60",
                "",
                "[0.2,1]",
                "30",
                "",
                "",
            ]
            with (
                patch("builtins.input", side_effect=responses),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main([]), 0)
            self.assertTrue((root / "results/ROLL_FRE_A0000_NAIL_P.txt").exists())
