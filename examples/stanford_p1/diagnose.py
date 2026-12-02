"""Isolate P1 spectral and verification discrepancies with fixed-model checks."""

import argparse
import csv
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
from compare import HERE, load_data
from scipy import integrate, signal

from pyfer import getfr, read_history, run


def ode_prediction(model, estimate, control, dt):
    """Independent continuous-time calculation for P1's single delayed input."""
    m, f, g, h, hd, d, tau = [
        np.array(model[k]) for k in ("M", "F", "G", "H", "Hdot", "D", "Tau")
    ]
    if g.shape[1] != 1 or len(np.unique(tau)) != 1:
        raise ValueError("P1 oracle requires one steering input and one delay")
    bias = np.array([estimate[f"state_bias[{i}]"] for i in range(len(f))])
    offset = np.array([estimate[f"output_bias[{i}]"] for i in range(len(h))])
    t = np.arange(len(control)) * dt
    delay = float(tau[0, 0])
    basis = np.linalg.solve(m, f)
    force = np.linalg.solve(m, g[:, 0])
    constant = np.linalg.solve(m, bias)
    # Integrate at each actual knot of the delayed, piecewise-linear input.
    # This includes the jump from zero prehistory to the first recorded value.
    knots = np.unique(np.r_[0.0, (t + delay)[t + delay < t[-1]], t[-1]])
    state = np.zeros((len(t), len(f)))
    x = np.zeros(len(f))
    for start, stop in itertools.pairwise(knots):
        if start < delay:
            u0, u1 = 0.0, 0.0
        else:
            u0, u1 = np.interp([start - delay, stop - delay], t, control)
        slope = (u1 - u0) / (stop - start)

        def rhs(s, y, u0, slope, start):
            return basis @ y + constant + force * (u0 + slope * (s - start))

        solution = integrate.solve_ivp(
            rhs,
            (start, stop),
            x,
            method="DOP853",
            args=(u0, slope, start),
            dense_output=True,
            rtol=1e-10,
            atol=1e-12,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        mask = (t >= start) & (t <= stop)
        if np.any(mask):
            state[mask] = solution.sol(t[mask]).T
        x = solution.y[:, -1]
    u = np.interp(t - delay, t, control, left=0.0)
    xdot = state @ basis.T + constant + u[:, None] * force
    return state @ h.T + xdot @ hd.T + u[:, None] * d[:, 0] + offset


def diagnose(data, results):
    load_data(data, False)
    case = json.loads((HERE / "p1.json").read_text())
    record = case["verify"]["record"]
    path = data.resolve() / record["path"]
    raw = read_history(path, "MAT")
    t = np.arange(len(raw.data)) * raw.dt
    subset = (t >= record["start"]) & (t <= record["stop"])
    control = signal.resample_poly(raw.channels(["delta"])[subset, 0], 1, 20)
    ver = json.loads((results / "P1_VERIFY.json").read_text())
    prediction = np.array(ver["prediction"])
    oracle = ode_prediction(ver["model"], ver["estimated"], control, ver["dt"])
    diff = oracle - prediction
    weights = np.array(case["verify"]["weights"])
    model = case["derivid"]["model"]
    with (HERE / "table3.csv").open() as stream:
        params = {r["parameter"]: float(r["estimate"]) for r in csv.DictReader(stream)}
    case["verify"]["model"] = {
        k: [[params.get(v, v) for v in row] for row in mat] for k, mat in model.items()
    }
    record["path"] = str(path)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "published.json"
        case["results"] = str(Path(tmp) / "results")
        manifest.write_text(json.dumps(case))
        replay = json.loads(run("VERIFY", manifest)[0].read_text())
    wt = 9.15185838

    def spectral(name):
        w, _, phase, coh, *_ = getfr(name, directory=results)
        angle = (np.interp(wt, w, phase) + 180) % 360 - 180
        return {"phase_deg": float(angle), "coherence": float(np.interp(wt, w, coh))}

    measured = np.array(ver["measured"])
    errors = (prediction - measured) * weights
    energy = np.sum(errors**2, axis=0)
    ts = ver["time_origin"] + np.arange(len(control)) * ver["dt"]
    baseline = (ts >= 2) & (ts < 4)
    held = control > 0.17

    def ratio(trace):
        dy = np.mean(trace[held], axis=0) - np.mean(trace[baseline], axis=0)
        return float(dy[0] / dy[2])

    sweep = read_history(data / "P1_Final_Sweep.mat", "MAT")
    return {
        "beta_at_9_15186_rad_s": {
            "longest_window": spectral("P1_FRE_A0000_del_beta"),
            "composite": spectral("P1_COM_ABCDE_del_beta"),
        },
        "weighted_jrms": ver["jrms"],
        "tic": ver["tic"],
        "ode_check": {
            "rmse_by_channel": np.sqrt(np.mean(diff**2, axis=0)).tolist(),
            "weighted_rms_difference": float(np.sqrt(np.mean((diff * weights) ** 2))),
            "oracle_jrms": float(
                np.sqrt(np.mean(((oracle - measured) * weights) ** 2))
            ),
        },
        "table3_parameters_in_same_verify_case": {
            "jrms": replay["jrms"],
            "tic": replay["tic"],
        },
        "held_out": {
            "measured_peak_ay": float(measured[:, 0].max()),
            "predicted_peak_ay": float(prediction[:, 0].max()),
            "weighted_squared_error_fraction": dict(
                zip(ver["outputs"], energy / energy.sum())
            ),
            "peak_abs_sweep_steering": float(abs(sweep.channels(["delta"])).max()),
            "peak_abs_verify_steering": float(abs(raw.channels(["delta"])).max()),
            "high_steering_interval_s": [float(ts[held][0]), float(ts[held][-1])],
            "high_steering_measured_delta_ay_per_delta_r": ratio(measured),
            "high_steering_predicted_delta_ay_per_delta_r": ratio(prediction),
        },
    }


def isolate_window(previous, current):
    """Change which saved spectral windows supply the same COMPOSITE calculation."""
    from pyfer import Response, composite

    # Use the original 15-second window bin, including its full precision.
    with (
        np.load(previous / "P1_FRE.npz") as old,
        np.load(current / "P1_FRE.npz") as new,
    ):
        grid = old["omega0"]
        w = grid[np.argmin(abs(grid - 9.15185838))]
        scenarios = {
            "original": [],
            "only_15s_updated": [0],
            "other_four_updated": [1, 2, 3, 4],
            "all_updated": [0, 1, 2, 3, 4],
        }
        result = {}
        for scenario, updated in scenarios.items():
            responses = []
            for idx in range(5):
                mask = "".join(c if i == idx else "0" for i, c in enumerate("ABCDE"))
                axis, *columns = (new if idx in updated else old)[mask + "_del_beta"]
                xx, yy, re, im, averages = [np.interp([w], axis, c) for c in columns]
                responses.append(
                    Response(np.array([w]), xx, yy, re + 1j * im, averages)
                )
            merged = composite(responses)
            result[scenario] = float(np.angle(merged.transfer[0], deg=True))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--previous-results",
        type=Path,
        help="0.2.0 P1 results for the window-by-window experiment",
    )
    args = parser.parse_args()
    result = diagnose(args.data, args.results)
    if args.previous_results:
        result["window_ablation_phase_deg"] = isolate_window(
            args.previous_results, args.results
        )
    print(json.dumps(result, indent=2, allow_nan=False))
