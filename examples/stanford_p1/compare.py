"""Run P1 identification and verification using the two original public MAT records."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from pyfer import getfr, run

HERE = Path(__file__).resolve().parent
REVISION = "55bb40c93f904390543d4498063baf9db70b1da7"
DIGESTS = {
    "P1_Final_Sweep.mat": "92a4a4b074e093158c45cd0dafac8a9adf6faef8d642baee6f01d981bb101838",
    "P1_Final_Verify.mat": "8487fbecf3033f145771b52f00b4b00e601b6d02dab5b22a9d9ca6a2056fda3d",
}


def load_data(directory, fetch):
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        path = directory / name
        if path.exists():
            data = path.read_bytes()
        elif fetch:
            url = f"https://raw.githubusercontent.com/KarthickPN/System-Identification/{REVISION}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
        else:
            raise ValueError(f"missing {path}. Supply the MAT files or use --fetch")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"P1 checksum mismatch for {name}")
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                temporary.write_bytes(data)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def compare(data, output):
    config = json.loads((HERE / "p1.json").read_text())
    output = output.resolve()
    config["results"] = str(output)
    for record in [config["records"][0], config["verify"]["record"]]:
        record["path"] = str(data.resolve() / record["path"])
    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp) / "p1.json"
        case.write_text(json.dumps(config))
        for stage in ("FRESPID", "COMPOSITE", "DERIVID", "VERIFY"):
            run(stage, case)
    points = np.genfromtxt(
        HERE / "figure6.csv", delimiter=",", names=True, encoding="utf8", dtype=None
    )
    errors = {}
    for channel in np.unique(points["output"]):
        p = points[points["output"] == channel]
        w, db, phase, coherence, *_ = getfr(
            f"P1_COM_ABCDE_del_{channel}", directory=output
        )
        if min(p["rad_s"]) < w[0] or max(p["rad_s"]) > w[-1]:
            raise ValueError(f"reference landmarks outside {channel} response")
        e = np.interp(p["rad_s"], w, db) - p["magnitude_db"]
        f = (np.interp(p["rad_s"], w, phase) - p["phase_deg"] + 180) % 360 - 180
        errors[channel] = {
            "points": len(e),
            "rms_db": float(np.sqrt(np.mean(e**2))),
            "rms_phase_deg": float(np.sqrt(np.mean(f**2))),
            "rms_coherence": float(
                np.sqrt(
                    np.mean((np.interp(p["rad_s"], w, coherence) - p["coherence"]) ** 2)
                )
            ),
        }
    measured = json.loads((output / "P1_VERIFY.json").read_text())
    fitted = json.loads((output / "P1_DERIVID.json").read_text())
    parameters = {}
    with (HERE / "table3.csv").open() as stream:
        for row in csv.DictReader(stream):
            name = row.pop("parameter")
            accuracy = fitted["parameter_accuracy"][name]
            parameters[name] = {
                "estimate": fitted["parameters"][name],
                "cr_percent": accuracy["cr_percent"],
                "insensitivity_percent": accuracy["insensitivity_percent"],
                "published": {key: float(value) for key, value in row.items()},
            }
    published_costs = {
        "ay": 50.596,
        "beta": 67.586,
        "p": 102.906,
        "phi": 86.560,
        "r": 17.592,
    }
    costs = {}
    for item in fitted["response_costs"]:
        channel = config["outputs"][item["output"]]
        costs[channel] = {
            "cost": item["cost"],
            "published_cost": published_costs[channel],
        }
    return {
        "data_revision": REVISION,
        "figure6_errors": errors,
        "derivid": {
            "mean_cost": fitted["cost"],
            "published_mean_cost": 65.048,
            "rank": fitted["rank"],
            "parameters": parameters,
            "response_costs": costs,
        },
        "verify": {
            "samples": measured["samples"],
            "jrms": measured["jrms"],
            "tic": measured["tic"],
            "published_jrms": 1.802724,
            "published_tic": 0.1007995,
            "before_bias_fit": measured["before_estimation"],
            "published_before_bias_fit": {"jrms": 2.452724, "tic": 0.1434361},
        },
    }


def plot(output, target):
    from matplotlib.figure import Figure

    points = np.genfromtxt(
        HERE / "figure6.csv", delimiter=",", names=True, encoding="utf8", dtype=None
    )
    fig = Figure(figsize=(10, 8), layout="constrained")
    axes = fig.subplots(3, 2)
    for col, name in enumerate(("r", "beta")):
        w, db, phase, *_ = getfr(f"P1_COM_ABCDE_del_{name}", directory=output)
        p = points[points["output"] == name]
        for ax, values, ref, label in [
            (axes[0, col], db, p["magnitude_db"], "Magnitude (dB)"),
            (axes[1, col], phase, p["phase_deg"], "Phase (deg)"),
        ]:
            keep = (w >= 1) & (w <= 35)
            ax.semilogx(
                w[keep], values[keep], color="#127284", label="Pyfer composite"
            )
            ax.semilogx(p["rad_s"], ref, "ko", ms=4, label="Published CIFER 6.3 trace")
            ax.set(xlabel="Frequency (rad/s)", ylabel=label)
    axes[0, 0].set_title("Yaw rate / steering")
    axes[0, 1].set_title("Sideslip / steering")
    axes[0, 0].legend(fontsize=8)
    v = json.loads((output / "P1_VERIFY.json").read_text())
    t = v["time_origin"] + np.arange(v["samples"]) * v["dt"]
    for ax, j, scale, label in [
        (axes[2, 0], 2, 57.3, "Yaw rate (deg/s)"),
        (axes[2, 1], 0, 1.0, "Lateral acceleration (ft/s²)"),
    ]:
        ax.plot(
            t, scale * np.array(v["measured"])[:, j], color="#243b53", label="Measured"
        )
        ax.plot(
            t,
            scale * np.array(v["prediction"])[:, j],
            "--",
            color="#c06127",
            label="Pyfer with fitted biases",
        )
        ax.set(xlabel="Time in verification record (s)", ylabel=label)
    axes[2, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(True, alpha=0.22)
    fig.suptitle("Stanford P1 steering sweep and independent verification maneuver")
    fig.savefig(target, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("p1-data"))
    parser.add_argument("--out", type=Path, default=Path("p1-results"))
    parser.add_argument(
        "--fetch", action="store_true", help="download the pinned MAT files if absent"
    )
    parser.add_argument(
        "--plot", action="store_true", help="also render a comparison figure"
    )
    args = parser.parse_args()
    load_data(args.data, args.fetch)
    summary = compare(args.data, args.out)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "comparison.json").write_text(report + "\n")
    print(report)
    if args.plot:
        plot(args.out, args.out / "comparison.png")


if __name__ == "__main__":
    main()
