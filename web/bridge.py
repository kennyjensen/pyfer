"""Project Pyfer case outputs into browser plots. Runs on CPython and Pyodide."""

import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from pyfer import load_observation, run
from pyfer.exchange import response_columns
from pyfer.model import model_observation


def relative(name):
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or ".." in path.parts
        or any(c in name for c in ("\\", ":", "\0"))
    ):
        raise ValueError(f"Expected a project-relative path, got {name!r}")
    return path


def check_paths(value):
    if isinstance(value, list):
        for item in value:
            check_paths(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {
                "path",
                "response",
                "source_model",
                "model",
                "results",
            } and isinstance(item, str):
                relative(item)
            if key in {"flight", "event"} and isinstance(item, str):
                relative(item)
            check_paths(item)


def columns(file):
    with file.open() as stream:
        first = stream.readline().strip().lower()
        if first == "omega_rad_s,magnitude_db,phase_deg,coherence":
            return np.loadtxt(stream, delimiter=",", ndmin=2).T
        return response_columns(stream)[:4]


def series(name, x, magnitude, phase=None, coherence=None, secondary=None):
    return {
        "name": name,
        "x": x,
        "magnitude": magnitude,
        "phase": phase,
        "coherence": coherence,
        "secondary": secondary,
    }


def on_grid(w, values, x):
    return np.interp(x, w, values, left=np.nan, right=np.nan)


def observation_coherence(file, settings, omega):
    w, _, _, coherence = columns(file)
    if settings.get("log_points") is None:
        return on_grid(w, coherence, omega)
    # Reuse the engine's selection mask before interpolating in log-frequency.
    retained = load_observation(
        file, settings.get("band"), settings.get("minimum_coherence", 0)
    ).omega
    return on_grid(np.log(retained), on_grid(w, coherence, retained), np.log(omega))


def aligned(measured, model):
    good = np.flatnonzero(np.isfinite(measured) & np.isfinite(model))
    if not good.size:
        return model
    i = good[0]
    return model + 360 * np.round((measured[i] - model[i]) / 360)


def input_path(root, case, name):
    path = relative(name)
    if path.parts[:1] == ("results",):
        return root.joinpath(case.get("results", "results"), *path.parts[1:])
    return root / path


def prerequisites(stage, case, root):
    """Resolve missing case-owned inputs using Pyfer's output naming convention."""
    name = case["case"]
    out = root / case.get("results", "results")
    order = []

    def producer(ref):
        if not isinstance(ref, str):
            return
        path = input_path(root, case, ref)
        if path.is_file() or path.parent != out:
            return
        for fit in ("NAVFIT", "DERIVID"):
            if fit.lower() in case and path.name == f"{name}_{fit}.json":
                return fit
        if "records" in case and path.suffix == ".txt":
            for tag, program in (
                ("FRE", "FRESPID"),
                ("MIS", "MISOSA"),
                ("COM", "COMPOSITE"),
            ):
                if path.stem.startswith(f"{name}_{tag}_"):
                    return program

    def visit(step, visiting):
        if step is None or step in order:
            return
        if step in visiting:
            raise ValueError(f"Circular analysis dependency at {step}")
        dependencies = []
        if step in {"MISOSA", "COMPOSITE"} and case.get("casein", name) == name:
            conditioned = (
                case.get(
                    "composite_source", "MIS" if len(case["inputs"]) > 1 else "FRE"
                )
                == "MIS"
            )
            dependencies.append(
                "MISOSA" if step == "COMPOSITE" and conditioned else "FRESPID"
            )
        elif step == "VERIFY":
            dependencies.append(producer(case["verify"]["model"]))
        elif step == "NAVFIT":
            cfg = case["navfit"]
            dependencies.append(producer(cfg.get("source_model", cfg.get("response"))))
        elif step == "DERIVID":
            dependencies.extend(
                producer(o["response"]) for o in case["derivid"]["observations"]
            )
        for dependency in dependencies:
            visit(dependency, visiting | {step})
        order.append(step)

    visit(stage, set())
    return order


def display(root, case, stage, paths, reference):
    traces, params = [], {}
    primary, comparison, domain = "Pyfer estimate", None, "frequency"
    if stage in {"FRESPID", "MISOSA", "COMPOSITE"}:
        for path in paths:
            w, db, phase, coh = columns(path)
            key = path.stem.split("_")
            ref = None
            if reference and key[-2:] == ["ETA", "Q"]:
                rw, rd, rp = np.loadtxt(
                    root / relative(reference), delimiter=",", skiprows=1
                ).T
                cmp_phase = on_grid(rw, rp, w)
                ref = {
                    "magnitude": on_grid(rw, rd, w),
                    "phase": aligned(phase, cmp_phase),
                }
                comparison = "Simulation truth"
            traces.append(
                series(f"{key[-2]} → {key[-1]} · {key[-3]}", w, db, phase, coh, ref)
            )
    elif stage == "NAVFIT":
        cfg = case["navfit"]
        fit = json.loads(paths[0].read_text())
        coh = None
        if "response" in cfg:
            file = input_path(root, case, cfg["response"])
            obs = load_observation(
                file,
                cfg.get("band"),
                cfg.get("minimum_coherence", 0),
                log_points=cfg.get("log_points"),
            )
            coh = observation_coherence(file, cfg, obs.omega)
            primary = "Measured"
        else:
            model = cfg["source_model"]
            if isinstance(model, str):
                model = json.loads(input_path(root, case, model).read_text())
            obs = model_observation(
                model,
                cfg["band"],
                cfg.get("log_points", 50),
                cfg.get("output", 0),
                cfg.get("control", 0),
            )
            primary = "Source model"
        w = obs.omega
        s = 1j * w
        h = (
            np.polyval(fit["numerator"], s)
            / np.polyval(fit["denominator"], s)
            * np.exp(-s * fit["delay"])
        )
        phase = np.rad2deg(np.unwrap(np.angle(obs.transfer)))
        traces.append(
            series(
                "Transfer function",
                w,
                20 * np.log10(abs(obs.transfer)),
                phase,
                coh,
                {
                    "magnitude": 20 * np.log10(abs(h)),
                    "phase": aligned(phase, np.rad2deg(np.unwrap(np.angle(h)))),
                },
            )
        )
        params = fit
        comparison = "Model fit"
    elif stage == "DERIVID":
        fit = json.loads(paths[0].read_text())
        for c, obs in zip(fit["curves"], case["derivid"]["observations"], strict=True):
            file = input_path(root, case, obs["response"])
            phase = np.array(c["measured_phase"])
            traces.append(
                series(
                    f"Input {c['control'] + 1} → output {c['output'] + 1}",
                    c["omega"],
                    c["measured_db"],
                    phase,
                    observation_coherence(file, obs, c["omega"]),
                    {
                        "magnitude": c["fitted_db"],
                        "phase": aligned(phase, np.array(c["fitted_phase"])),
                    },
                )
            )
        params = dict(fit["parameters"], cost=fit["cost"])
        primary, comparison = "Measured", "Model fit"
    elif stage == "VERIFY":
        fit = json.loads(paths[0].read_text())
        t = fit["time_origin"] + np.arange(fit["samples"]) * fit["dt"]
        for i, label in enumerate(fit["outputs"]):
            traces.append(
                series(
                    label,
                    t,
                    np.array(fit["measured"])[:, i],
                    secondary={"magnitude": np.array(fit["prediction"])[:, i]},
                )
            )
        params = {k: fit[k] for k in ("rmse", "jrms", "tic")}
        primary, comparison, domain = "Measured", "Predicted", "time"
    if not traces:
        raise ValueError("The selected stage produced no plottable responses.")
    return {
        "stage": stage,
        "domain": domain,
        "primary": primary,
        "comparison": comparison,
        "traces": traces,
        "parameters": params,
    }


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, list):
        return [clean(x) for x in value]
    if isinstance(value, dict):
        return {key: clean(x) for key, x in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def analyze(root, case, stage, reference=None):
    root = Path(root)
    check_paths(case)
    casefile = root / "case.json"
    index = 0
    while casefile.exists():
        index += 1
        casefile = root / f"case-{index}.json"
    casefile.write_text(json.dumps(case, indent=2))
    stages = prerequisites(stage, case, root)
    for step in stages:
        paths = run(step, casefile)
    view = display(root, case, stage, paths, reference)
    view["stages"] = stages
    return json.dumps(clean(view), allow_nan=False)


def export_results(root, destination):
    root = Path(root)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(root))
