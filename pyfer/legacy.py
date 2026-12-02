"""Python bindings for the documented CIFER-MATLAB spectral case commands."""

import json
import re
from pathlib import Path

import numpy as np

from . import session
from .case import _spectral
from .exchange import (
    _path,
    destination,
    getfr,
    response_columns,
    write_response_file,
    writefr,
)
from .utilities import combine_responses

__all__ = [
    "caselist",
    "cifarith",
    "cifrms",
    "composite",
    "frespid",
    "getfr",
    "misosa",
    "writefr",
]


def _template(stage):
    values = {
        "casename": "",
        "caseid": "",
        "comments": "",
        "caseout": "",
        "controls": [],
        "outputs": [],
        "winon": [],
        "frall": "Y",
        "frcalc": [],
        "plot": "N",
    }
    if stage == "FRESPID":
        values.update(
            source=1,
            thfile=[],
            thdt=0,
            flghtnum=[],
            evntnum=[],
            strttim=[],
            stoptim=[],
            conchnl=[],
            conscfac=[],
            outchnl=[],
            outscfac=[],
            conunit=[],
            outunit=[],
            crosscor="N",
            conditioning=[],
            condunit="Hz",
            winlen=[],
            winid=[],
            minfft=[],
            maxfft=[],
            winoutpt=[],
            windec=[],
            outpts=1000,
        )
    else:
        values.update(casein="")
    if stage == "COMPOSITE":
        values["inpgm"] = "FRE"
    return values


def _name(name):
    if not re.fullmatch(r"[A-Za-z0-9]{1,8}", name):
        raise ValueError("case name must be 1 to 8 alphanumeric characters")
    return name


def _at(values, index, default):
    return values[index] if index < len(values) else default


def _settings(fields):
    inputs, outputs = fields["controls"], fields["outputs"]
    channels = {}
    for prefix, names in [("con", inputs), ("out", outputs)]:
        for k, name in enumerate(names):
            row = _at(fields[prefix + "chnl"], k, [name])
            scales = _at(fields[prefix + "scfac"], k, [])
            channels[name] = {
                raw: _at(scales, j, 1.0) for j, raw in enumerate(row) if raw
            }
    kind = {1: "TYPE1", 5: "CIFERTEXT", 8: "CTDIF", 4: "MAT"}.get(fields["source"])
    if not kind:
        raise ValueError("unsupported time history source")
    records = []
    files = fields["evntnum"] if kind == "TYPE1" else fields["thfile"]
    for j, item in enumerate(files):
        if not item:
            continue
        source = {"format": kind}
        if kind == "TYPE1":
            source.update(flight=fields["flghtnum"][j], event=item, dt=fields["thdt"])
        else:
            source["path"] = item
            if fields["thdt"]:
                source["dt"] = fields["thdt"]
        if _at(fields["strttim"], j, 0):
            source["start"] = fields["strttim"][j]
        if _at(fields["stoptim"], j, 0):
            source["stop"] = fields["stoptim"][j]
        records.append(source)
    ops = []
    if fields["conditioning"]:
        for kind, value in zip(*fields["conditioning"], strict=True):
            if kind in [1, 2]:
                ops.append({"rate_hz": value})
            elif kind == 3 and fields["condunit"] == "Hz":
                ops.append({"lowpass_hz": value})
            elif kind:
                raise ValueError("unsupported conditioning operation or unit")
    case = {
        "inputs": inputs,
        "outputs": outputs,
        "windows": fields["winlen"],
        "channels": channels,
        "conditioning": ops,
        "records": records,
        "cross_inputs": fields["crosscor"] == "Y",
        "points": fields["outpts"],
        "overlap": 0.8,
    }
    options = []
    for k, window in enumerate(case["windows"]):
        low = _at(fields["minfft"], k, 0)
        high = _at(fields["maxfft"], k, 0)
        opt = {
            "points": _at(fields["winoutpt"], k, 0) or case["points"],
            "decimation": _at(fields["windec"], k, 1) or 1,
        }
        if high:
            opt["band"] = [low or 2 * np.pi / window, high]
        elif low:
            raise ValueError("maxfft required with minfft")
        options.append(opt)
    case["window_options"] = options
    return case


def _command(stage, case, mode, changes, directory):
    template = _template(stage)
    if case is None:
        if changes or mode != 1:
            raise ValueError("case required")
        return template
    root = session.database(directory).resolve()

    def record(name):
        return root / "cases" / f"{stage}_{_name(name)}.json"

    values = (
        json.loads(record(case).read_text()) if isinstance(case, str) else dict(case)
    )
    if len(changes) % 2 or mode not in (1, 2, 3):
        raise ValueError("expected mode 1, 2 or 3 and field/value pairs")
    values.update(zip(changes[::2], changes[1::2]))
    extra = values.keys() - template.keys()
    if extra:
        raise ValueError(f"unsupported {stage} fields {sorted(extra)}")
    values = template | values
    if mode == 1:
        return values
    with destination(record(values["casename"])) as temp:
        temp.write_text(json.dumps(values, indent=2) + "\n")
    if mode == 2:
        return values
    if values["plot"] != "N":
        raise ValueError(
            "legacy plot device requested, export the stored response for plotting"
        )
    result_name = _name(values["caseout"] or values["casename"])
    out = session.results(root / "results")
    if stage == "FRESPID":
        settings = _settings(values)
    else:
        upstream = _name(values["casein"] or values["casename"])
        source = values.get("inpgm", "FRE")
        if source not in {"FRE", "MIS"}:
            raise ValueError("inpgm must be FRE or MIS")
        with np.load(out / f"{upstream}_{source}.npz") as saved:
            settings = json.loads(str(saved["settings"]))
        settings.update(casein=upstream, composite_source=source)
    if values["winon"]:
        settings["active_windows"] = [
            idx for idx, v in enumerate(values["winon"]) if v == "*"
        ]
    pairs = []
    for j, o in enumerate(values["outputs"] or settings["outputs"]):
        flags = _at(values["frcalc"], j, [])
        for k, i in enumerate(values["controls"] or settings["inputs"]):
            if _at(flags, k, "") == "*" if values["frcalc"] else values["frall"] == "Y":
                pairs.append([i, o])
    if not pairs:
        raise ValueError("empty frequency response selection")
    settings["pairs"] = pairs
    _spectral(stage, root, out, result_name, settings)
    return values


def frespid(case=None, mode=1, *changes, directory=None):
    return _command("FRESPID", case, mode, changes, directory)


def misosa(case=None, mode=1, *changes, directory=None):
    return _command("MISOSA", case, mode, changes, directory)


def composite(case=None, mode=1, *changes, directory=None):
    return _command("COMPOSITE", case, mode, changes, directory)


def _utility_options(fields, case, changes):
    if isinstance(case, dict):
        settings = dict(case)
    elif case == 0:
        settings = {}
    else:
        raise ValueError("expected a utility structure or 0")
    if len(changes) % 2:
        raise ValueError("expected field/value pairs")
    settings.update(zip(changes[::2], changes[1::2]))
    if not settings.keys() <= fields.keys():
        raise ValueError("unknown utility field")
    return fields | settings


def _response_source(name, source, directory):
    if source.upper() == "D":
        return getfr(name, directory=directory)
    if source.upper() == "F":
        with (Path(directory or ".") / name).open() as stream:
            stream.readline()
            return response_columns(stream)
    raise ValueError("source must be D or F")


def cifrms(case=None, *changes, directory=None):
    """RMS utility with the published structure and field/value calling convention."""
    from scipy.integrate import cumulative_trapezoid

    from .utilities import rms

    fields = {
        "name": "",
        "source": "D",
        "io": "I",
        "spower": 0,
        "minfreq": 0.0,
        "maxfreq": 0.0,
        "toscrn": "ON",
    }
    if case is None and not changes:
        return fields
    settings = _utility_options(fields, case, changes)
    source, io = settings["source"].upper(), settings["io"].upper()
    data = _response_source(settings["name"], source, directory)
    if io not in ("I", "O"):
        raise ValueError("io must be I or O")
    w, density = data[0], data[4 if io == "I" else 5]
    low, high, power = (settings[k] for k in ("minfreq", "maxfreq", "spower"))
    if int(power) != power:
        raise ValueError("spower must be an integer")
    if low == high and low != 0:
        if not 0 < low <= 1:
            raise ValueError("fractional RMS target must lie in (0,1]")
        ms, full = rms(w, density, power=power)
        accumulated = cumulative_trapezoid(
            density * w ** (2 * power), x=w / (2 * np.pi), initial=0.0
        )
        idx = min(len(w) - 1, np.searchsorted(accumulated, ms * low**2))
        result = (full, np.sqrt(accumulated[idx]), len(w), w[0], w[-1], w[idx])
    else:
        lo, hi = low or w[0], high or w[-1]
        ms, value = rms(w, density, [lo, hi], power)
        result = (ms, value, int(np.sum((w >= lo) & (w <= hi))), lo, hi)
    if settings["toscrn"].upper() == "ON":
        print(" ".join(f"{v:.8g}" for v in result))
    return result


def cifarith(case=None, *changes, directory=None):
    """Utility 9, with complex arithmetic, scales, powers of s and output grid selection."""
    fields = {
        "names": ["", ""],
        "scalefac": [1, 1],
        "spower": [0, 0],
        "op": "*",
        "outname": "",
        "outid": "",
        "cohopt": "N",
        "isource": "D",
        "osource": "D",
        "minfreq": 0,
        "maxfreq": 0,
        "nvalue": 0,
        "unit": "RAD",
        "toscrn": "ON",
    }
    if case is None and not changes:
        return fields
    config = _utility_options(fields, case, changes)
    a, b = [_response_source(n, config["isource"], directory) for n in config["names"]]
    unit = str(config["unit"]).upper()
    if unit not in {"HZ", "RAD", "0"}:
        raise ValueError("unit must be RAD or Hz")
    factor = 2 * np.pi if unit == "HZ" else 1.0
    low = config["minfreq"] * factor or max(a[0][0], b[0][0])
    high = config["maxfreq"] * factor or min(a[0][-1], b[0][-1])
    n = config["nvalue"] or 1000
    if not np.isfinite([low, high]).all() or low >= high or int(n) != n or n < 2:
        raise ValueError(
            "cifarith needs an increasing band and at least two grid points"
        )
    w = np.linspace(low, high, int(n))
    db, phase = combine_responses(
        a, b, w, config["op"], config["scalefac"], config["spower"]
    )
    cohopt = config["cohopt"].upper()
    if cohopt not in {"Y", "N"}:
        raise ValueError("cohopt must be Y or N")
    coh = np.interp(w, a[0], a[3]) if cohopt == "Y" else np.ones_like(w)
    target = config["outname"]
    if not target:
        raise ValueError("outname required")
    if config["osource"].upper() == "D":
        path = _path(target, directory)
    elif config["osource"].upper() == "F":
        path = Path(directory or ".") / target
    else:
        raise ValueError("osource must be D or F")
    write_response_file(path, config["outid"] or target, w, db, phase, coh)
    if config["toscrn"].upper() == "ON":
        print(f"{path}    {len(w)} values    {low:g}–{high:g} rad/s")


def caselist(pgm, *, directory=None):
    """List named records by the CIFER–MATLAB program codes in Appendix G."""
    if not isinstance(pgm, (int, np.integer)) or not 1 <= pgm <= 14:
        raise ValueError("program code must be an integer from 1 to 14")
    root = session.database(directory)
    out = session.results(root / "results")
    spectral = {1: "FRESPID", 2: "MISOSA", 3: "COMPOSITE"}
    if pgm == 14:
        return sorted(p.stem for p in out.glob("*.txt"))
    if pgm in (12, 13):
        suffix = "_DERIVID" if pgm == 12 else "_VERIFY"
        return sorted(
            p.stem.removesuffix(suffix) for p in out.glob("*" + suffix + ".json")
        )
    names = set()
    if pgm in spectral:
        prefix = spectral[pgm] + "_"
        names.update(
            p.stem.removeprefix(prefix)
            for p in (root / "cases").glob(prefix + "*.json")
        )
    for path in root.glob("*.json"):
        try:
            case = json.loads(path.read_text())
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(case, dict) or not isinstance(case.get("case"), str):
            continue
        if (
            pgm in (4, 11)
            and ("derivid" if pgm == 4 else "verify") in case
            or pgm in (1, 3)
            and all(k in case for k in ["inputs", "outputs", "windows", "records"])
            or pgm == 2
            and len(case.get("inputs", [])) > 1
            and "windows" in case
        ):
            names.add(case["case"])
    return sorted(names)
