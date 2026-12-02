"""Line-oriented editing of the main analysis inputs from the numbered menu."""

import json
import re
from pathlib import Path

from .exchange import destination


def _field(label, current, parse=str):
    hint = f" [{current}]" if current not in (None, "") else ""
    answer = input(f"{label}{hint} > ").strip()
    if answer:
        return parse(answer)
    if current in (None, ""):
        raise ValueError(f"{label} is required")
    return current


def _names(label, names):
    return _field(label, " ".join(names)).replace(",", " ").split()


def _numbers(label, values):
    return [float(x) for x in _names(label, [str(v) for v in values])]


def _json(label, value):
    return json.loads(_field(label, json.dumps(value)))


def _histories(case):
    case["inputs"] = _names("Controls", case.get("inputs", []))
    case["outputs"] = _names("Observers", case.get("outputs", []))
    previous = case.get("records", [])
    count = int(_field("Number of events", len(previous) or 1))
    if count < 1:
        raise ValueError("at least one event required")
    records = []
    for idx in range(count):
        src = dict(previous[idx]) if idx < len(previous) else {}
        src["format"] = _field(
            f"Event {idx + 1} format (TYPE1, CIFERTEXT, CTDIF, MAT)",
            src.get("format", "CIFERTEXT"),
        ).upper()
        if src["format"] == "TYPE1":
            src["flight"] = int(_field("Flight number", src.get("flight")))
            src["event"] = int(_field("Event number", src.get("event")))
            src["dt"] = float(_field("Sample period (s)", src.get("dt")))
        else:
            src["path"] = _field("Time-history file", src.get("path"))
        records.append(src)
    case["records"] = records
    case["channels"] = _json(
        "Composite-channel scale factors", case.get("channels", {})
    )
    case["conditioning"] = _json(
        "Conditioning operations", case.get("conditioning", [])
    )
    case["windows"] = _numbers("Window lengths (s)", case.get("windows", []))
    case["overlap"] = float(_field("Window overlap fraction", case.get("overlap", 0.5)))
    band = _json("Frequency band (rad/s), or null for FFT bins", case.get("band"))
    if band is not None:
        case["band"] = band
        case["points"] = int(_field("Frequency points", case.get("points", 256)))
    else:
        case.pop("band", None)
    case["cross_inputs"] = (
        _field(
            "Cross-correlate controls (Y/N)", "Y" if case.get("cross_inputs") else "N"
        ).upper()
        == "Y"
    )


def edit(stage, path):
    path = Path(path)
    case = json.loads(path.read_text()) if path.exists() else {}
    case["case"] = _field("Case", case.get("case", path.stem))
    if not re.fullmatch(
        r"[A-Za-z0-9]{1,12}" if stage in ("DERIVID", "VERIFY") else r"[A-Za-z0-9]{1,8}",
        case["case"],
    ):
        raise ValueError("invalid case name")
    if stage == "FRESPID":
        _histories(case)
    elif stage in {"MISOSA", "COMPOSITE"}:
        if "inputs" not in case:
            source = path.parent / _field("Source FRESPID case file", "")
            inherited = json.loads(source.read_text())
            for field in (
                "records",
                "inputs",
                "outputs",
                "windows",
                "overlap",
                "band",
                "points",
                "channels",
                "conditioning",
                "window_options",
                "results",
            ):
                if field in inherited:
                    case[field] = inherited[field]
            case["casein"] = inherited["case"]
        case["pairs"] = _json(
            "Control/observer pairs",
            case.get(
                "pairs", [[i, o] for i in case["inputs"] for o in case["outputs"]]
            ),
        )
        if stage == "COMPOSITE":
            case["composite_source"] = _field(
                "Source program (FRE/MIS)",
                case.get(
                    "composite_source", "MIS" if len(case["inputs"]) > 1 else "FRE"
                ),
            ).upper()
    elif stage == "NAVFIT":
        config = case.setdefault("navfit", {})
        source = _field(
            "Source (response/model)",
            "model" if "source_model" in config else "response",
        ).lower()
        if source == "model":
            config.pop("response", None)
            config["source_model"] = _json(
                "Source model file (quoted) or model object",
                config.get("source_model", "model.json"),
            )
            config["band"] = _numbers(
                "Model frequency band (rad/s)", config.get("band", [0.1, 10])
            )
            config["output"] = int(
                _field("Source observer index", config.get("output", 0))
            )
            config["control"] = int(
                _field("Source control index", config.get("control", 0))
            )
        elif source == "response":
            config.pop("source_model", None)
            config["response"] = _field(
                "Measured frequency-response file", config.get("response")
            )
        else:
            raise ValueError("select response or model")
        config["numerator"] = _numbers(
            "Initial numerator coefficients", config.get("numerator", [1])
        )
        config["denominator"] = _numbers(
            "Initial denominator coefficients", config.get("denominator", [1, 1])
        )
        config["delay"] = float(_field("Initial delay (s)", config.get("delay", 0)))
        for field in ["fixed_numerator", "fixed_denominator"]:
            config[field] = _json(
                field.replace("_", " ").capitalize() + " coefficient indices",
                config.get(field, []),
            )
        config["fit_delay"] = (
            _field(
                "Estimate delay (Y/N)", "Y" if config.get("fit_delay", True) else "N"
            ).upper()
            == "Y"
        )
    elif stage == "DERIVID":
        config = case.setdefault("derivid", {})
        config["model"] = _json(
            "Model matrices and sensor filters (numeric or named coefficients)",
            config.get("model", {"F": [["a"]], "G": [["b"]], "H": [[1]], "D": [[0]]}),
        )
        config["parameters"] = _names(
            "Free parameters", config.get("parameters", ["a", "b"])
        )
        config["initial"] = _numbers("Initial values", config.get("initial", [-1, 1]))
        config["constraints"] = _json(
            "Named fixed or derived parameters", config.get("constraints", {})
        )
        config["relations"] = _json(
            "Equality and inequality relations", config.get("relations", [])
        )
        bounds = _json(
            "Independent parameter bounds (null for unbounded)", config.get("bounds")
        )
        if bounds is not None:
            config["bounds"] = bounds
        else:
            config.pop("bounds", None)
        config["observations"] = _json(
            "Measured responses",
            config.get(
                "observations",
                [{"response": "response.txt", "output": 0, "control": 0}],
            ),
        )
        config["coherence_weight"] = _json(
            "Weight by coherence", config.get("coherence_weight", False)
        )
        config["reduction"] = _json(
            "Structure reduction settings", config.get("reduction", {})
        )
    elif stage == "VERIFY":
        config = case.setdefault("verify", {})
        config["model"] = _json(
            "Model file (quoted) or matrix object",
            config.get("model", f"results/{case['case']}_DERIVID.json"),
        )
        config["record"] = _json(
            "Time-history source", config.get("record", {"path": "record.ct"})
        )
        config["inputs"] = _names("Controls", config.get("inputs", []))
        config["outputs"] = _names("Observers", config.get("outputs", []))
        config["model_outputs"] = _json(
            "Observer indices in model",
            config.get("model_outputs", list(range(len(config["outputs"])))),
        )
        config["weights"] = _numbers(
            "Observer weights", config.get("weights", [1] * len(config["outputs"]))
        )
        estimation = _json(
            "Initial states and biases to estimate", config.get("estimate", {})
        )
        if estimation:
            config["estimate"] = estimation
        else:
            config.pop("estimate", None)
    with destination(path) as temp:
        temp.write_text(json.dumps(case, indent=2) + "\n")
    return path
