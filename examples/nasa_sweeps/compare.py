"""Reproduce the two NASA sweeps and compare the estimated pitch-rate response."""

import argparse
import json
from pathlib import Path

import numpy as np

from pyfer import composite, frespid, misosa, read_history

HERE = Path(__file__).resolve().parent


def errors(response, ref, key):
    w = ref["omega_rad_s"]
    if w[0] < response.omega[0] or w[-1] > response.omega[-1]:
        raise ValueError("comparison frequencies outside the estimate")
    db = np.interp(w, response.omega, 20 * np.log10(abs(response.transfer)))
    phase = np.interp(
        w, response.omega, np.rad2deg(np.unwrap(np.angle(response.transfer)))
    )
    d = db - ref[key + "_db"]
    p = (phase - ref[key + "_phase_deg"] + 180) % 360 - 180
    return {
        "points": len(w),
        "rms_db": float(np.sqrt(np.mean(d**2))),
        "rms_phase_deg": float(np.sqrt(np.mean(p**2))),
    }


def draw(ax, ref, field, estimate, label, color):
    w = estimate.omega
    keep = (w >= ref["omega_rad_s"][0]) & (w <= ref["omega_rad_s"][-1])
    if field == "db":
        y = 20 * np.log10(abs(estimate.transfer))
    else:
        y = np.rad2deg(np.unwrap(np.angle(estimate.transfer)))
        j = np.flatnonzero(keep)[0]
        y += 360 * round((ref["true_phase_deg"][0] - y[j]) / 360)
    ax.semilogx(w[keep], y[keep], color=color, lw=1.5, label=label)


def compare(plot=None):
    results = {}
    if plot:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 6), layout="constrained")
        axes = fig.subplots(2, 2, sharex="col")
    for col, name in enumerate(["long", "short"]):
        ref = np.genfromtxt(HERE / (name + "_reference.csv"), names=True, delimiter=",")
        history = read_history(HERE / (name + ".ct"))
        # One grid spacing for all windows; enforce one cycle as the lower limit.
        duration = len(history.data) * history.dt
        windows = [round(duration / k, 2) for k in [3, 4, 6, 8, 12]]
        estimates = []
        for length in windows:
            first = int(np.ceil(2 * np.pi / length / 0.025))
            spectrum = frespid(
                [history.data],
                history.dt,
                length,
                overlap=0.8,
                band=(first * 0.025, 10),
                points=401 - first,
            )
            estimates.append(misosa(spectrum, 0, 1))
        response = composite(estimates)
        vs_true = errors(response, ref, "true")
        result = {
            "samples": len(history.data),
            "windows_s": windows,
            "vs_truth": vs_true,
        }
        if name == "long":
            result["vs_cifer"] = errors(response, ref, "cifer")
        else:
            # Independent reanalysis of the explicitly specified single window.
            single = misosa(
                frespid(
                    [history.data], history.dt, 4, overlap=0.5, band=(1, 10), points=361
                ),
                0,
                1,
            )
            result["single_4s_vs_truth"] = errors(single, ref, "true")
            periodogram = np.genfromtxt(
                HERE / "short_periodogram.csv", delimiter=",", names=True
            )
            result["single_4s_vs_nasa_periodogram"] = errors(
                single, periodogram, "periodogram"
            )
        results[name] = result
        if plot:
            for row, field in enumerate(["db", "phase_deg"]):
                ax = axes[row, col]
                ax.semilogx(
                    ref["omega_rad_s"],
                    ref["true_" + field],
                    color="#333333",
                    label="Published simulation truth",
                )
                if name == "long":
                    ax.semilogx(
                        ref["omega_rad_s"],
                        ref["cifer_" + field],
                        "o",
                        ms=3,
                        mfc="none",
                        color="#bf5d24",
                        label="Published CIFER",
                    )

                else:
                    ax.semilogx(
                        periodogram["omega_rad_s"],
                        periodogram["periodogram_" + field],
                        "x",
                        ms=4,
                        color="#bf5d24",
                        label="NASA 4 s periodogram",
                    )
                draw(ax, ref, field, response, "Pyfer composite", "#087e80")
                if name == "short":
                    draw(ax, ref, field, single, "Pyfer 4 s window", "#976e1e")
                ax.set_ylabel("Magnitude (dB)" if row == 0 else "Phase (deg)")
                ax.grid(alpha=0.2)
            axes[0, col].set_title(
                "109 s sweep" if name == "long" else "20 s sweep, lower damping"
            )
            axes[0, col].legend(fontsize=8)
            axes[1, col].set_xlabel("Frequency (rad/s)")
    if plot:
        fig.savefig(plot, dpi=160)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.plot), indent=2, allow_nan=False))
