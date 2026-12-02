"""Run saved cases. All filenames in a case resolve relative to the case file."""

import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal

from . import session
from .constraints import ModelConstraints
from .exchange import destination, response_columns
from .history import History, read_history, read_type1
from .model import (
    DERIVID_PHASE_SCALE,
    Observation,
    StateSpace,
    model_observation,
    navfit,
    reduce_derivatives,
    verification_metrics,
    verify,
    verify_biases,
)
from .spectral import Response, Spectrum, composite, frespid, misosa


def _record(base, source, names, channels=None, conditioning=None):
    channels = channels or {}
    mapping = [channels.get(name, {name: 1.0}) for name in names]
    raw_names = list(dict.fromkeys(key for row in mapping for key in row))
    if source.get("format", "").upper() == "TYPE1":
        flight, event = str(source["flight"]), str(source["event"])
        root = (
            base
            / Path(source.get("path", session.histories()))
            / f"F{flight}"
            / f"E{event}"
        )
        data = [read_type1(root / f"{n}E{event}.{flight}") for n in raw_names]
        history = History(source["dt"], raw_names, np.column_stack(data))
    else:
        path = base / source["path"]
        if not path.exists():
            path = session.histories(base) / source["path"]
        history = read_history(
            path, source.get("format", "CIFERTEXT"), source.get("dt")
        )
    t = np.arange(len(history.data)) * history.dt
    keep = (t >= source.get("start", 0)) & (t <= source.get("stop", t[-1]))
    selected = history.channels(raw_names)[keep]
    gains = np.array([[row.get(n, 0.0) for row in mapping] for n in raw_names])
    data, dt = selected @ gains, history.dt
    for operation in conditioning or []:
        if "lowpass_hz" in operation:
            sos = signal.butter(4, operation["lowpass_hz"], fs=1 / dt, output="sos")
            data = signal.sosfiltfilt(sos, data, axis=0)
        elif "rate_hz" in operation:
            ratio = Fraction(str(operation["rate_hz"] * dt)).limit_denominator(10000)
            if ratio <= 0:
                raise ValueError("resampling ratio must be positive")
            data = signal.resample_poly(
                data, ratio.numerator, ratio.denominator, axis=0
            )
            dt /= float(ratio)
        else:
            raise ValueError(f"unknown conditioning operation {operation}")
    return History(dt, names, data)


def load_observation(
    path,
    band=None,
    minimum_coherence=0.0,
    output=0,
    control=0,
    *,
    coherence_weight=False,
    log_points=None,
):
    with open(path) as stream:
        header = stream.readline().strip().lower()
        if header == "omega_rad_s,magnitude_db,phase_deg,coherence":
            w, db, phase, coh = np.loadtxt(stream, delimiter=",", ndmin=2).T
            h = 10 ** (db / 20) * np.exp(1j * np.deg2rad(phase))
        else:
            w, _, _, coh, _, _, _, real, imag, _ = response_columns(stream)
            h = real + 1j * imag
    keep = (
        np.isfinite(h)
        & np.isfinite(w)
        & (w > 0)
        & (abs(h) > 0)
        & ((coh >= minimum_coherence) | (np.isnan(coh) & (minimum_coherence == 0)))
    )
    if band is not None:
        keep &= (w >= band[0]) & (w <= band[1])
    w, h, coh = w[keep], h[keep], coh[keep]
    if log_points is not None:
        if not len(w) or log_points < 2 or np.any(np.diff(w) <= 0):
            raise ValueError(
                "logarithmic sampling needs ordered data and at least two points"
            )
        grid = np.geomspace(w[0], w[-1], log_points)
        axis = np.log(w)
        mag = np.interp(np.log(grid), axis, np.log(abs(h)))
        phase = np.interp(np.log(grid), axis, np.unwrap(np.angle(h)))
        h = np.exp(mag + 1j * phase)
        coh = np.interp(np.log(grid), axis, coh)
        w = grid
    if coherence_weight and (
        np.any(~np.isfinite(coh)) or np.any((coh < 0) | (coh > 1))
    ):
        raise ValueError(
            "coherence weighting requires finite magnitude-squared coherence in [0,1]"
        )
    weight = (1.58 * np.expm1(-coh)) ** 2 if coherence_weight else 1.0
    return Observation(w, h, weight, output, control)


def _spectral(stage, base, out, name, case):
    inputs, outputs, windows = case["inputs"], case["outputs"], case["windows"]
    channels = list(dict.fromkeys(inputs + outputs))
    if (
        not 1 <= len(windows) <= 5
        or not 1 <= len(inputs) <= 10
        or not 1 <= len(outputs) <= 20
        or any(not re.fullmatch(r"[A-Za-z0-9]{1,4}", n) for n in channels)
    ):
        raise ValueError(
            "check windows (1–5), inputs (1–10), outputs (1–20) and channel names"
        )
    if len(inputs) != len(set(inputs)) or len(outputs) != len(set(outputs)):
        raise ValueError("channel lists must be unique")
    pairs = case.get("pairs", [[i, o] for i in inputs for o in outputs])
    if any(i not in inputs or o not in outputs for i, o in pairs):
        raise ValueError("pair references unknown channel")
    if stage == "FRESPID":
        records = [
            _record(base, src, channels, case.get("channels"), case.get("conditioning"))
            for src in case["records"]
        ]
        if not records or any(
            not np.isclose(r.dt, records[0].dt, atol=0) for r in records
        ):
            raise ValueError("records require matching sampling periods")
        if case.get("cross_inputs", False):
            pairs = pairs + [
                [i, j] for k, i in enumerate(inputs) for j in inputs[k + 1 :]
            ]
    source = case.get("composite_source", "MIS" if len(inputs) > 1 else "FRE")
    if source not in {"FRE", "MIS"}:
        raise ValueError("composite_source must be FRE or MIS")
    signature = json.dumps(
        {
            k: case.get(k)
            for k in (
                "windows",
                "overlap",
                "band",
                "points",
                "channels",
                "records",
                "conditioning",
                "inputs",
                "outputs",
                "window_options",
            )
        },
        sort_keys=True,
    )
    upstream = case.get("casein", name)
    if not re.fullmatch(r"[A-Za-z0-9]{1,8}", upstream):
        raise ValueError("invalid input case name")
    pgm = {"FRESPID": "FRE", "MISOSA": "MIS", "COMPOSITE": "COM"}[stage]
    selected = case.get("active_windows", list(range(len(windows))))
    if (
        not selected
        or any(k not in range(len(windows)) for k in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("invalid active window indices")
    mask_all = "".join(c if j in selected else "0" for j, c in enumerate("ABCDE"))
    arrays = {"signature": signature, "settings": json.dumps(case)}
    combined, files = {}, []
    store = None
    if stage != "FRESPID":
        input_pgm = "FRE" if stage == "MISOSA" else source
        store = np.load(out / f"{upstream}_{input_pgm}.npz")
    try:
        if store is not None and str(store["signature"]) != signature:
            raise ValueError(
                "case settings changed since the source stage, rerun the source stage"
            )
        for idx in selected:
            mask = "".join(c if j == idx else "0" for j, c in enumerate("ABCDE"))
            if stage == "FRESPID":
                opt = case.get("window_options", [{}] * len(windows))[idx]
                spectrum = frespid(
                    [r.data for r in records],
                    records[0].dt,
                    windows[idx],
                    case.get("overlap", 0.5),
                    opt.get("band", case.get("band")),
                    opt.get("points", case.get("points", 256)),
                )
                stride = opt.get("decimation", 1)
                if not isinstance(stride, int) or stride < 1:
                    raise ValueError("frequency decimation must be a positive integer")
                spectrum = Spectrum(
                    spectrum.omega[::stride],
                    spectrum.matrix[::stride],
                    spectrum.averages,
                )
                arrays[f"matrix{idx}"] = spectrum.matrix
                arrays[f"omega{idx}"] = spectrum.omega
                arrays[f"averages{idx}"] = spectrum.averages
            elif stage == "MISOSA":
                spectrum = Spectrum(
                    store[f"omega{idx}"],
                    store[f"matrix{idx}"],
                    float(store[f"averages{idx}"]),
                )
            for i, o in pairs:
                key = f"{mask}_{i}_{o}"
                if stage == "COMPOSITE":
                    w, xx, yy, real, imag, count = store[key]
                    combined.setdefault((i, o), []).append(
                        Response(w, xx, yy, real + 1j * imag, count)
                    )
                else:
                    others = (
                        [channels.index(n) for n in inputs if n != i]
                        if stage == "MISOSA"
                        else []
                    )
                    r = misosa(spectrum, channels.index(i), channels.index(o), others)
                    arrays[key] = np.array(
                        [r.omega, r.gxx, r.gyy, r.gxy.real, r.gxy.imag, r.averages]
                    )
                    files.append(_save_response(out, name, pgm, mask, i, o, r))
    finally:
        if store is not None:
            store.close()
    for (i, o), values in combined.items():
        files.append(
            _save_response(out, name, "COM", mask_all, i, o, composite(values))
        )
    if stage != "COMPOSITE":
        with destination(out / f"{name}_{pgm}.npz") as temp, open(temp, "wb") as stream:
            np.savez(stream, **arrays)
    return files


def _save_response(out, name, program, mask, i, o, response):
    key = f"{name}_{program}_{mask}_{i}_{o}"
    path = out / f"{key}.txt"
    with destination(path) as temp:
        response.save(temp, key)
    return path


def run(stage, casefile):
    path = Path(casefile).resolve()
    case = json.loads(path.read_text())
    base = path.parent
    name, stage = case["case"], stage.upper()
    if not re.fullmatch(
        r"[A-Za-z0-9]{1,12}" if stage in ("DERIVID", "VERIFY") else r"[A-Za-z0-9]{1,8}",
        name,
    ):
        raise ValueError("invalid case name")
    out = base / case.get("results", session.results("results"))

    def input_path(filename):
        ref = Path(filename)
        if ref.parts and ref.parts[0] == "results":
            return out.joinpath(*ref.parts[1:])
        return base / ref

    if stage in {"FRESPID", "MISOSA", "COMPOSITE"}:
        return _spectral(stage, base, out, name, case)
    if stage not in {"NAVFIT", "VERIFY", "DERIVID"}:
        raise ValueError(f"unknown program {stage}")
    config = case[stage.lower()]
    if stage == "NAVFIT":
        if "source_model" in config:
            if "response" in config:
                raise ValueError("choose a source_model or a measured response")
            source = config["source_model"]
            if isinstance(source, str):
                source = json.loads(input_path(source).read_text())
            obs = model_observation(
                source,
                config["band"],
                config.get("log_points", 50),
                config.get("output", 0),
                config.get("control", 0),
            )
        else:
            obs = load_observation(
                input_path(config["response"]),
                config.get("band"),
                config.get("minimum_coherence", 0.0),
                coherence_weight=config.get("coherence_weight", False),
                log_points=config.get("log_points"),
            )
        result = navfit(
            obs,
            config["numerator"],
            config["denominator"],
            config.get("delay", 0.0),
            config.get("fit_delay", True),
            config.get("phase_scale", 7.0),
            fixed_numerator=config.get("fixed_numerator", []),
            fixed_denominator=config.get("fixed_denominator", []),
        )
    elif stage == "DERIVID":
        parameters = config["parameters"]

        constraints = ModelConstraints(
            parameters, config.get("constraints", {}), config.get("relations", [])
        )

        def build(values):
            mapping = constraints.values(values)

            def resolve(entry):
                if isinstance(entry, str):
                    if entry not in mapping:
                        raise ValueError(f"unknown model parameter {entry!r}")
                    return mapping[entry]
                if isinstance(entry, list):
                    return [resolve(v) for v in entry]
                if isinstance(entry, dict):
                    return {k: resolve(v) for k, v in entry.items()}
                return entry

            return StateSpace(**resolve(config["model"]))

        observations = [
            load_observation(
                input_path(o["response"]),
                o.get("band"),
                o.get("minimum_coherence", 0.0),
                o.get("output", 0),
                o.get("control", 0),
                coherence_weight=o.get(
                    "coherence_weight", config.get("coherence_weight", False)
                ),
                log_points=o.get("log_points"),
            )
            for o in config["observations"]
        ]
        bounds = config.get("bounds")
        if bounds is None:
            bounds = (-np.inf, np.inf)
        else:
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError("bounds require a lower and an upper limit")
            bounds = [
                np.where(np.equal(side, None), default, side).astype(float)
                for side, default in zip(bounds, (-np.inf, np.inf))
            ]
        fit, values, diagnostics, fixed, steps = reduce_derivatives(
            build,
            observations,
            parameters,
            config["initial"],
            bounds,
            config.get("phase_scale", DERIVID_PHASE_SCALE),
            config.get("reduction"),
            constraints,
        )
        model = build(values)
        free = [name for name in parameters if name not in fixed]
        curves = []
        for obs in observations:
            h = model.frequency(obs.omega)[:, obs.output, obs.control]
            curves.append(
                {
                    "output": obs.output,
                    "control": obs.control,
                    "omega": obs.omega.tolist(),
                    "measured_db": (20 * np.log10(abs(obs.transfer))).tolist(),
                    "fitted_db": (20 * np.log10(abs(h))).tolist(),
                    "measured_phase": np.rad2deg(
                        np.unwrap(np.angle(obs.transfer))
                    ).tolist(),
                    "fitted_phase": np.rad2deg(np.unwrap(np.angle(h))).tolist(),
                }
            )
        result = {
            "curves": curves,
            "parameters": constraints.values(values),
            "fixed_parameters": fixed,
            "reduction_steps": steps,
            "cost": float(fit.cost),
            **diagnostics,
            "model": model.to_dict(),
        }
        if constraints.equations:
            result["constrained_parameters"] = config["constraints"]
            result["fixed_parameters"].update(
                {
                    k: result["parameters"][k]
                    for k in constraints.equations
                    if not constraints.dependencies[k]
                }
            )
        if constraints.relations:
            result["relations"] = config["relations"]
            result["active_constraint_rank"] = (
                len(free) - fit.tangent.shape[1] if "tangent" in fit else 0
            )
    elif stage == "VERIFY":
        model = config["model"]
        if isinstance(model, str):
            model = json.loads(input_path(model).read_text())
        if "numerator" in model:
            from scipy.signal import tf2ss

            model = StateSpace(
                *tf2ss(model["numerator"], model["denominator"]),
                Tau=[[model.get("delay", 0.0)]],
            )
        else:
            model = StateSpace(**model.get("model", model))
        if "model_outputs" in config:
            model = model.select_outputs(config["model_outputs"])
        record = _record(
            base,
            config["record"],
            list(dict.fromkeys(config["inputs"] + config["outputs"])),
            config.get("channels"),
            config.get("conditioning"),
        )
        adjustments = {}
        baseline_metrics = None
        weights = config.get("weights")
        measured = record.channels(config["outputs"])
        if "estimate" in config:
            if "initial_state" in config:
                raise ValueError("specify initial_state or estimate")
            original, _ = verify(model, record, config["inputs"], config["outputs"])
            baseline_metrics = verification_metrics(measured, original, weights)
            prediction, rmse, adjustments = verify_biases(
                model,
                record,
                config["inputs"],
                config["outputs"],
                weights=weights,
                **config["estimate"],
            )
        else:
            prediction, rmse = verify(
                model,
                record,
                config["inputs"],
                config["outputs"],
                config.get("initial_state"),
            )
        result = {
            "model": model.to_dict(),
            "outputs": config["outputs"],
            "dt": record.dt,
            "rmse": rmse.tolist(),
            "prediction": prediction.tolist(),
            "estimated": adjustments,
            "before_estimation": baseline_metrics,
            "measured": measured.tolist(),
            "time_origin": config["record"].get("start", 0),
            **verification_metrics(measured, prediction, weights),
            "samples": len(measured),
        }
    else:
        raise ValueError(f"unknown program {stage}")
    path = out / f"{name}_{stage}.json"
    with destination(path) as temp:
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return [path]
