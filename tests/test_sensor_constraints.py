import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyfer import History, Observation, StateSpace, derivid, run, verify
from pyfer.constraints import ModelConstraints
from pyfer.model import reduce_derivatives, verify_biases
from pyfer.reports import report


class SensorModels(unittest.TestCase):
    def test_frequency_paths_delays_and_reordered_outputs(self):
        model = StateSpace(
            [[-2]],
            [[1, 3]],
            [[1], [2]],
            [[1, 0], [0, 2]],
            Hdot=[[0.25], [-0.5]],
            Tau=[[0, 0.1], [0.15, 0]],
            sensors=[
                {"output": 0, "numerator": [2], "denominator": [1, 2]},
                {
                    "output": 0,
                    "control": 1,
                    "numerator": [1, 0.2],
                    "denominator": [1, 3],
                },
                {"output": 1, "control": 0, "numerator": [-3], "denominator": [1]},
            ],
        )
        w = np.geomspace(0.1, 20)
        s = 1j * w
        expected = np.empty((len(w), 2, 2), complex)
        expected[:, 0, 0] = ((1 + 0.25 * s) / (s + 2) + 1) * 2 / (s + 2)
        expected[:, 0, 1] = (
            (1 + 0.25 * s) * 3 / (s + 2) * (s + 0.2) / (s + 3) * np.exp(-0.1 * s)
        )
        expected[:, 1, 0] = (2 - 0.5 * s) / (s + 2) * (-3) * np.exp(-0.15 * s)
        expected[:, 1, 1] = (2 - 0.5 * s) * 3 / (s + 2) + 2
        np.testing.assert_allclose(model.frequency(w), expected)
        reordered = StateSpace(**model.to_dict()).select_outputs([1, 0])
        np.testing.assert_allclose(reordered.frequency(w), expected[:, [1, 0], :])
        self.assertIn("Sensor 0/1 numerator", report("MATRICES", model.to_dict()))

    def test_exact_filtered_step_ramp_bias_and_initial_condition(self):
        t = np.arange(100) * 0.05
        # (s+2)^-1 and (s+3)^-1 cascaded with different delays.
        model = StateSpace(
            [[-2]],
            [[1, 2]],
            [[1]],
            [[0, 0]],
            Tau=[[0.075, 0.13]],
            sensors=[{"output": 0, "numerator": [1], "denominator": [1, 3]}],
        )
        u = np.column_stack([np.ones(len(t)), t])

        def step(t):
            return 1 / 6 - np.exp(-2 * t) / 2 + np.exp(-3 * t) / 3

        def ramp(t):
            return t / 6 - (1 - np.exp(-2 * t)) / 4 + (1 - np.exp(-3 * t)) / 9

        forced = step(np.maximum(0, t - 0.075)) + 2 * ramp(np.maximum(0, t - 0.13))
        initial = np.exp(-2 * t) - np.exp(-3 * t)
        measured = forced + 1.25 * initial + 0.35 * step(t) - 0.12
        history = History(0.05, ["u", "v", "y"], np.c_[u, measured])
        y, _ = verify(model, history, ["u", "v"], ["y"], [1.25])
        np.testing.assert_allclose(y[:, 0], forced + 1.25 * initial, atol=1e-13)
        y, _, estimates = verify_biases(
            model,
            history,
            ["u", "v"],
            ["y"],
            initial_states=[0],
            state_biases=[0],
            output_biases=[0],
        )
        np.testing.assert_allclose(y[:, 0], measured, atol=1e-13)
        np.testing.assert_allclose(list(estimates.values()), [1.25, 0.35, -0.12])

    def test_differentiating_sensor_and_invalid_filters(self):
        t = np.arange(49) * 0.05
        h = History(0.05, ["u", "y"], np.c_[np.ones(len(t)), np.zeros(len(t))])
        # The sensor is s^2/(s+3), the plant is 1/(s+2).
        sensor = {"output": 0, "numerator": [1, 0, 0], "denominator": [1, 3]}
        model = StateSpace([[-2]], [[1]], [[1]], [[0]], sensors=[sensor])
        expected = -2 * np.exp(-2 * t) + 3 * np.exp(-3 * t)
        np.testing.assert_allclose(
            verify(model, h, ["u"], ["y"])[0][:, 0], expected, atol=1e-13
        )
        improper = StateSpace([[-2]], [[1]], [[1]], [[1]], sensors=[sensor])
        with self.assertRaisesRegex(ValueError, "proper combined"):
            verify(improper, h, ["u"], ["y"])
        for records in [
            [sensor, sensor],
            [dict(sensor, output=1)],
            [dict(sensor, denominator=[0])],
            [dict(sensor, numerator=[float("nan")])],
        ]:
            with self.subTest(records=records), self.assertRaises(ValueError):
                StateSpace([[-2]], [[1]], [[1]], [[0]], sensors=records)

    def test_path_only_filters_and_ambiguous_autonomous_response(self):
        t = np.arange(50) * 0.1
        m = StateSpace(
            [[-1]],
            [[0, 0]],
            [[1]],
            [[1, 1]],
            sensors=[
                {"output": 0, "control": 1, "numerator": [2], "denominator": [1, 2]}
            ],
        )
        h = History(0.1, ["u", "v", "y"], np.c_[t * 0 + 1, t * 0 + 1, t * 0])
        np.testing.assert_allclose(
            verify(m, h, ["u", "v"], ["y"])[0][:, 0], 2 - np.exp(-2 * t)
        )
        with self.assertRaisesRegex(ValueError, "output-wide"):
            verify(m, h, ["u", "v"], ["y"], [1])


class ConstraintCases(unittest.TestCase):
    def test_sensor_fit_case_roundtrip(self):
        w = np.geomspace(0.1, 15, 60)
        s = 1j * w
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            obs = []
            for i, g in enumerate([1.5, -3]):
                h = g * 4 / (s**2 + 1.2 * s + 4)
                path = tmp / f"obs{i}.csv"
                np.savetxt(
                    path,
                    np.c_[
                        w, 20 * np.log10(abs(h)), np.angle(h, deg=True), np.ones(len(w))
                    ],
                    delimiter=",",
                    comments="",
                    header="omega_rad_s,magnitude_db,phase_deg,coherence",
                )
                obs.append({"response": path.name, "output": i})
            case = {
                "case": "SHARED",
                "derivid": {
                    "model": {
                        "F": [[-1]],
                        "G": [[0]],
                        "H": [[0], [0]],
                        "D": [["g"], ["g2"]],
                        "sensors": [
                            {
                                "output": i,
                                "numerator": ["n0"],
                                "denominator": [1, "d1", "d0"],
                            }
                            for i in range(2)
                        ],
                    },
                    "parameters": ["g", "wn", "zeta"],
                    "initial": [1.2, 2.4, 0.4],
                    "constraints": {
                        "n0": "d0",
                        "g2": "-2*g",
                        "d1": "2*zeta*wn",
                        "d0": "wn^2",
                    },
                    "bounds": [[0.1, 0.5, 0.1], [5, 5, 1]],
                    "observations": obs,
                },
            }
            casefile = tmp / "case.json"
            casefile.write_text(json.dumps(case))
            result = json.loads(run("DERIVID", casefile)[0].read_text())
            self.assertLess(result["cost"], 1e-12)
            self.assertEqual(result["rank"], 3)
            self.assertAlmostEqual(result["parameters"]["d1"], 1.2)
            self.assertAlmostEqual(result["parameters"]["g2"], -3)
            model = StateSpace(**result["model"])
            np.testing.assert_allclose(
                model.frequency(w)[:, 0, 0], 6 / (s**2 + 1.2 * s + 4)
            )
            case["navfit"] = {
                "source_model": "results/SHARED_DERIVID.json",
                "output": 1,
                "band": [0.1, 15],
                "numerator": [-10],
                "denominator": [1, 1, 3],
                "fit_delay": False,
            }
            casefile.write_text(json.dumps(case))
            nav = json.loads(run("NAVFIT", casefile)[0].read_text())
            np.testing.assert_allclose(nav["denominator"], [1, 1.2, 4])
            np.testing.assert_allclose(nav["numerator"], [-12])

            t = np.arange(110) * 0.04
            wd = np.sqrt(4 - 0.6**2)
            step = 1 - np.exp(-0.6 * t) * (np.cos(wd * t) + 0.6 / wd * np.sin(wd * t))
            np.savetxt(
                tmp / "heldout.ct",
                np.c_[np.ones(len(t)), -3 * step],
                header=".04\nu y",
                comments="",
            )
            case["verify"] = {
                "model": "results/SHARED_DERIVID.json",
                "model_outputs": [1],
                "record": {"path": "heldout.ct"},
                "inputs": ["u"],
                "outputs": ["y"],
            }
            casefile.write_text(json.dumps(case))
            ver = json.loads(run("VERIFY", casefile)[0].read_text())
            self.assertLess(ver["jrms"], 1e-10)
            self.assertEqual(ver["model"]["sensors"][0]["output"], 0)

    def test_reduction_preserves_relations_even_when_all_variables_fixed(self):
        w = np.array([1, 2, 3])
        obs = [
            Observation(w, np.ones(3) * v, [0.25, 1][i], i, 0)
            for i, v in enumerate([2, 3])
        ]

        def build(x):
            return StateSpace([[-1]], [[0]], [[0], [0]], [[x[0]], [x[1]]])

        constraints = ModelConstraints(["a", "b"], {}, ["a+b >= 4"])
        _, values, _, fixed, steps = reduce_derivatives(
            build,
            obs,
            ["a", "b"],
            [2, 3],
            ([0.1, 0.1], [6, 6]),
            7,
            {
                "candidates": {"a": 1.5, "b": 1.5},
                "insensitivity_percent": 0,
                "max_cost_increase": 10000,
            },
            constraints,
        )
        self.assertEqual(len(fixed), 1)
        self.assertGreaterEqual(sum(values), 4 - 1e-7)
        self.assertTrue(any(not step["accepted"] for step in steps))

    def test_nonlinear_relation_and_coupled_limit(self):
        w = np.array([1.0, 2.0, 3.0])
        obs = [Observation(w, np.full(3, v), 1, i, 0) for i, v in enumerate([3, 4])]

        def build(x):
            return StateSpace([[-1]], [[0]], [[0], [0]], [[x[0]], [x[1]]])

        def fit(relations):
            constraints = ModelConstraints(["a", "b"], {"area": "a*b"}, relations)
            return reduce_derivatives(
                build,
                obs,
                ["a", "b"],
                [1.3, 1.5],
                ([0.1, 0.1], [6, 6]),
                7,
                constraints=constraints,
            )

        eq = fit(["area == 6"])
        np.testing.assert_allclose(eq[1], [3 / np.sqrt(2), 4 / np.sqrt(2)], rtol=1e-6)
        self.assertEqual(eq[2]["rank"], 1)
        cap = fit(["-1 <= a+b <= 5", "area >= 1"])
        self.assertAlmostEqual(sum(cap[1]), 5, places=7)
        self.assertGreater(cap[0].cost, 0)
        self.assertAlmostEqual(
            np.mean([p["cost"] for p in cap[2]["response_costs"]]), cap[0].cost
        )

    def test_feasible_zero_delay_on_coupled_boundary(self):
        constraints = ModelConstraints(["a", "b"], {"tau": "a-b"}, ["tau>=0"])
        w = np.geomspace(0.3, 5, 15)

        def build(x):
            delay = constraints.values(x)["tau"]
            return StateSpace(
                [[-1]], [[0]], [[0], [0]], [[x[0]], [x[1]]], Tau=[[delay], [0]]
            )

        obs = [
            Observation(w, np.full(len(w), v), 1, i, 0) for i, v in enumerate([1, 2])
        ]
        fit = derivid(build, obs, [2, 1], ([0.1, 0.1], [5, 5]), constraints=constraints)
        self.assertGreaterEqual(constraints.values(fit.x)["tau"], 0)
        np.testing.assert_allclose(fit.x, np.sqrt(2), rtol=3e-6)
        self.assertEqual(fit.tangent.shape, (2, 1))

    def test_fixed_bounds_algebra_and_invalid_constraints(self):
        f = ModelConstraints(
            ["x"], {"a": "cos(x) + sqrt(1+x**2)", "b": "-a", "c": 2}, []
        )
        self.assertEqual(f.values([0]), {"x": 0, "a": 2, "b": -2, "c": 2})
        for defs, rels in [
            ({"a": "b", "b": "a"}, []),
            ({"b": "missing"}, []),
            ({"x": 0}, []),
            ({}, ["x > 2"]),
            ({"b": "(1).__class__"}, []),
            ({"b": "open('a')"}, []),
        ]:
            with self.subTest(defs=defs, rels=rels), self.assertRaises(ValueError):
                ModelConstraints(["x"], defs, rels)

        def build(x):
            return StateSpace([[-1]], [[0]], [[0]], [[x[0]]])

        obs = [Observation([1], [2], 1)]
        args = build, obs, ["x"], [2], ([2], [2]), 7
        fit, _, _, fixed, _ = reduce_derivatives(
            *args, constraints=ModelConstraints(["x"], {}, ["x>=2"])
        )
        self.assertEqual(fixed, {"x": 2})
        self.assertEqual(fit.cost, 0)
        with self.assertRaisesRegex(ValueError, "violate"):
            reduce_derivatives(*args, constraints=ModelConstraints(["x"], {}, ["x>=3"]))

    def test_published_lawler_comparison(self):
        path = Path(__file__).resolve().parents[1] / "examples/lawler/compare.py"
        report = runpy.run_path(str(path))["compare"]()
        self.assertEqual(report["in_band_points"], 11)
        for key, db, deg in [
            ("published_coefficients_vs_published_curve", 0.01, 0.05),
            ("open_refit_vs_published_curve_in_band", 0.06, 0.2),
            ("table13_sensor_vs_table16_roots", 0.01, 0.05),
        ]:
            self.assertLess(report[key]["rms_db"], db)
            self.assertLess(report[key]["rms_phase_deg"], deg)
