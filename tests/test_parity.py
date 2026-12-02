import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyfer import (
    History,
    Observation,
    StateSpace,
    bandwidth,
    load_observation,
    run,
    use_sifdef,
    verification_metrics,
)
from pyfer.cli import main
from pyfer.exchange import getfr, writefr
from pyfer.legacy import cifrms
from pyfer.model import reduce_derivatives, verify_biases
from pyfer.session import create_project, database, read_sifdef, results, select_project


class Parity(unittest.TestCase):
    def test_negative_coherence_exponent(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "obs.csv"
            path.write_text(
                "omega_rad_s,magnitude_db,phase_deg,coherence\n1,0,0,.6\n2,0,0,1\n"
            )
            obs = load_observation(path, coherence_weight=True)
            np.testing.assert_allclose(obs.weight, [0.508, 0.998], atol=0.001)

    def test_normalized_response_cost_and_curvature(self):
        def build(x):
            return StateSpace([[-1]], [[0]], [[1], [1]], [[x[0]], [x[0]]])

        def constant(w, gain, output=0):
            return Observation(w, np.full(len(w), gain), 1, output, 0)

        short, long = np.arange(1.0, 5), np.arange(1.0, 50)
        # Equal path contributions despite unequal numbers of bins.
        obs = [constant(short, 1), constant(long, 4, 1)]
        fit, values, diag, _, _ = reduce_derivatives(
            build, obs, ["gain"], [1.5], ([0.1], [6]), 7
        )
        self.assertAlmostEqual(values[0], 2, places=5)
        self.assertAlmostEqual(fit.cost, 20 * (20 * np.log10(2)) ** 2, places=6)
        self.assertAlmostEqual(
            np.mean([v["cost"] for v in diag["response_costs"]]), fit.cost
        )
        self.assertAlmostEqual(
            diag["parameter_accuracy"]["gain"]["cr_bound"],
            2 * np.log(10) / (20 * np.sqrt(40)),
            places=6,
        )

    def test_structure_reduction_refits_and_rejects_expensive_drop(self):
        def build(params):
            return StateSpace([[-1]], [[params[1]]], [[1]], [[params[0]]])

        w = np.geomspace(0.1, 10, 30)
        obs = [Observation(w, build([2, 1e-4]).frequency(w)[:, 0, 0], 1)]
        fit, values, diag, fixed, steps = reduce_derivatives(
            build,
            obs,
            ["gain", "pole_gain"],
            [1.7, 0.1],
            ([-4, -1], [4, 1]),
            7,
            {
                "candidates": {"pole_gain": 0, "gain": 1},
                "insensitivity_percent": 0,
                "max_cost_increase": 0.01,
            },
        )
        self.assertEqual(fixed, {"pole_gain": 0})
        self.assertAlmostEqual(values[0], 2, places=3)
        self.assertLess(fit.cost, 0.01)
        self.assertEqual(diag["rank"], 1)
        self.assertEqual([x["accepted"] for x in steps], [True, False])

    def test_verification_weights_and_theil(self):
        actual = np.array([[2.0, 4.0], [3.0, 0.0]])
        pred = np.array([[1.0, 3.0], [1.0, 1.0]])
        weights = [2, 1]
        v = verification_metrics(actual, pred, weights)
        self.assertAlmostEqual(v["jrms"], np.sqrt(22 / 4))
        self.assertAlmostEqual(v["tic"], np.sqrt(22) / (np.sqrt(68) + np.sqrt(18)))
        self.assertIsNone(verification_metrics(actual * 0, pred * 0)["tic"])
        t = np.arange(10.0)
        h = History(
            0.1,
            ["U", "Y", "Z"],
            np.column_stack([t * 0, np.exp(-t / 10), 3 * np.exp(-t / 10)]),
        )
        m = StateSpace([[-1]], [[0]], [[1], [1]], [[0], [0]])
        _, _, bias = verify_biases(
            m, h, ["U"], ["Y", "Z"], initial_states=[0], weights=[2, 1]
        )
        self.assertAlmostEqual(bias["x0[0]"], 1.4)
        with self.assertRaises(ValueError):
            m.select_outputs([2])

    def test_preexisting_project_store_and_environment(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"DEFLOC": d}, clear=True),
        ):
            root = Path(d)
            old_store = root / "db/.open-cifer/P1"
            new_store = root / "db/.pyfer/P1"
            writefr("SAVED", [1, 2], [0, 0], directory=old_store / "results")
            path = create_project("P1", "sweep", root / "db", root / "raw")
            with use_sifdef(path):
                self.assertEqual(database(), old_store)
                self.assertEqual(list(getfr("SAVED")[0]), [1, 2])
            new_store.mkdir(parents=True)
            self.assertEqual(read_sifdef(path).database, new_store)
            with patch.dict(
                os.environ, {"CIFER_DATABASE": "old-db", "CIFER_RESULTS": "old-results"}
            ):
                self.assertEqual(database(), Path("old-db"))
                self.assertEqual(results(), Path("old-results"))
                with patch.dict(
                    os.environ, {"PYFER_DATABASE": "db", "PYFER_RESULTS": "results"}
                ):
                    self.assertEqual(database(), Path("db"))
                    self.assertEqual(results(), Path("results"))

    def test_sifdef_named_project(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"DEFLOC": d}):
            root = Path(d)
            (root / "raw").mkdir()
            p = create_project("P1", "sweep", root / "db files", root / "raw")
            with self.assertRaises(FileExistsError):
                create_project("P1", "sweep", root / "db files", root / "raw")
            select_project(p)
            with use_sifdef(p):
                writefr("TEST", [1, 2], [0, 0])
            self.assertEqual(getfr("TEST")[0][1], 2)
            self.assertTrue((root / "db files/.pyfer/P1/results/TEST.txt").is_file())
            other = root / "other"
            other.mkdir()
            path = other / "parent"
            path.write_text(
                'ARCRFT=Other\nANALYSIS=abc\nROOT="db files"\nLOGDEF="${ROOT}"\nTHLOC=raw\nexport ARCRFT ANALYSIS\n'
            )
            project = read_sifdef(path)
            self.assertEqual(read_sifdef(select_project(path)), project)
            with self.assertRaises(FileNotFoundError):
                getfr("TEST")
            bad = other / "bad"
            bad.write_text("ARCRFT=$(echo Other)\n")
            with self.assertRaises(ValueError):
                select_project(bad)
            self.assertEqual(read_sifdef(root / "SIFDEF"), project)

    def test_twelve_character_verify_and_session_outputs(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"DEFLOC": d}):
            root = Path(d)
            p = create_project("EX", "D", root, root)
            (root / "v.ct").write_text("0.1\nu y\n1 2\n1 2\n1 2\n")
            f = root / "mycase.json"
            f.write_text(
                json.dumps(
                    {
                        "case": "TWELVELETTER",
                        "verify": {
                            "inputs": ["u"],
                            "outputs": ["y"],
                            "record": {"path": "v.ct"},
                            "model": {"F": [[-1]], "G": [[0]], "H": [[0]], "D": [[2]]},
                        },
                    }
                )
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--sifdef", str(p), "VERIFY", str(f)]), 0)
            out = read_sifdef(p).database / "results/TWELVELETTER_VERIFY.json"
            self.assertEqual(json.loads(out.read_text())["tic"], 0)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["34", str(out)]), 0)
            self.assertIn("JRMS", stdout.getvalue())

    def test_rms_fraction_and_bandwidth(self):
        w = np.array([1.0, 2.0, 4.0, 8.0])
        with tempfile.TemporaryDirectory() as d:
            writefr(
                "DATA",
                w,
                np.zeros(4),
                np.zeros(4),
                np.ones(4),
                np.ones(4),
                np.full(4, 2),
                directory=d,
            )
            ms, total, *_ = cifrms(0, "name", "DATA", "toscrn", "OFF", directory=d)
            self.assertAlmostEqual(ms, 7 / (2 * np.pi))
            full, part, _, _, _, freq = cifrms(
                0,
                "name",
                "DATA",
                "minfreq",
                0.5,
                "maxfreq",
                0.5,
                "toscrn",
                "OFF",
                directory=d,
            )
            self.assertEqual(full, total)
            self.assertEqual(freq, 4)
            self.assertGreaterEqual(part, 0.5 * full)
        h = bandwidth(w, [12, 6, 0, -6], [-90, -135, -180, -225])
        self.assertEqual(h["phase_bandwidth_rad_s"], [2.0])
        crossing = h["phase_crossings"][0]
        self.assertEqual(crossing["gain_bandwidth_rad_s"], [2.0])
        self.assertAlmostEqual(crossing["phase_delay_s"], np.pi / 32)
        self.assertIsNone(
            bandwidth(w[:-1], [12, 6, 0], [-90, -135, -180])["phase_crossings"][0][
                "phase_delay_s"
            ]
        )

    def test_navfit_model_reduction_and_fixed_pole(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = {
                "case": "RED",
                "navfit": {
                    "source_model": {
                        "numerator": [2, 10],
                        "denominator": [1, 8, 15, 0],
                        "delay": 0.1,
                    },
                    "band": [0.2, 20],
                    "numerator": [1],
                    "denominator": [1, 1, 0],
                    "fixed_denominator": [2],
                    "delay": 0.06,
                },
            }
            path = base / "case.json"
            path.write_text(json.dumps(config))
            fit = json.loads(run("NAVFIT", path)[0].read_text())
            np.testing.assert_allclose(fit["denominator"], [1, 3, 0], atol=1e-7)
            np.testing.assert_allclose(fit["numerator"], [2], atol=1e-7)
            self.assertAlmostEqual(fit["delay"], 0.1, places=7)

    def test_matlab_arithmetic_and_case_directory(self):
        from pyfer.legacy import caselist, cifarith

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            axis = np.array([1, 2, 3]) * 2 * np.pi
            writefr(
                "UNIT", axis, [0, 0, 0], [0, 0, 0], [0.7, 0.8, 0.9], directory=results
            )
            cifarith(
                0,
                "names",
                ["UNIT", "UNIT"],
                "op",
                "/",
                "spower",
                [1, 0],
                "scalefac",
                [2, 1],
                "unit",
                "Hz",
                "minfreq",
                1.5,
                "maxfreq",
                2.5,
                "nvalue",
                5,
                "cohopt",
                "Y",
                "outname",
                "OUTPUT",
                "outid",
                "test derivative",
                "toscrn",
                "OFF",
                directory=results,
            )
            w, _, phase, coh, _, _, _, real, imag, _ = getfr(
                "OUTPUT", directory=results
            )
            np.testing.assert_allclose(real + 1j * imag, 2j * w, atol=1e-10)
            np.testing.assert_allclose(phase, 90)
            np.testing.assert_allclose(coh, np.linspace(0.75, 0.85, 5))
            self.assertEqual(
                (results / "OUTPUT.txt").read_text().splitlines()[0], "test derivative"
            )
            (root / "case.json").write_text(json.dumps({"case": "TEST", "verify": {}}))
            self.assertEqual(caselist(11, directory=root), ["TEST"])
            self.assertEqual(caselist(14, directory=root), ["OUTPUT", "UNIT"])
            cifarith(
                0,
                "names",
                ["UNIT.txt", "OUTPUT.txt"],
                "outname",
                "export.txt",
                "isource",
                "F",
                "osource",
                "F",
                "toscrn",
                "OFF",
                directory=results,
            )
            self.assertEqual(
                len((results / "export.txt").read_text().splitlines()), 1001
            )

    def test_result_utilities_multi_case_and_matrix_reports(self):
        from pyfer.reports import comparison_table, report

        a = {"parameters": {"g": 2}, "cost": 3, "model": {"F": [[-2]]}}
        b = {"parameters": {"g": 4}, "cost": 5, "model": {"F": [[-4]]}}
        table = comparison_table("DERREPORT", [("A", a), ("B", b)])
        self.assertIn("g\t2\t4", table)
        self.assertIn("Mean cost\t3\t5", table)
        self.assertIn(r"\begin{tabular}", report("MATRICES", a))
        self.assertIn("parameter,estimate,fixed", report("PARAMDUMP", b))
