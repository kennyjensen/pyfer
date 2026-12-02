"""Compare the published heave response and second-order sensor with Pyfer."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from pyfer import StateSpace, load_observation, run

HERE = Path(__file__).resolve().parent


def errors(h, reference):
    ratio = h / reference
    return {
        "rms_db": float(np.sqrt(np.mean((20 * np.log10(abs(ratio))) ** 2))),
        "rms_phase_deg": float(np.sqrt(np.mean(np.angle(ratio, deg=True) ** 2))),
    }


def plot_heave(path, w, flight, published, refit):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 6), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, units, ordinate in zip(
        axes,
        ["Magnitude (dB)", "Phase (degrees)"],
        [lambda h: 20 * np.log10(abs(h)), lambda h: np.rad2deg(np.unwrap(np.angle(h)))],
    ):
        ax.axvspan(0.2, 3, color="#edf2f4", label="Fitting band")
        ax.semilogx(
            w,
            ordinate(published),
            color="#005a85",
            linewidth=2.3,
            label="Published CIFER model",
        )
        ax.semilogx(w, ordinate(refit), "--", color="#cb6015", label="Pyfer refit")
        ax.semilogx(
            w, ordinate(flight), "ko", ms=3.7, label="Published flight response"
        )
        ax.set_ylabel(units)
        ax.grid(alpha=0.24)
    axes[0].legend(fontsize=9)
    axes[-1].set_xlabel("Angular frequency (rad/s)")
    fig.suptitle("Collective input to vertical acceleration at hover")
    fig.savefig(path, dpi=160)


def compare(plot=None):
    case = json.loads((HERE / "heave.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        case["results"] = tmp
        case["derivid"]["observations"][0]["response"] = str(HERE / "flight.csv")
        path = Path(tmp) / "case.json"
        path.write_text(json.dumps(case))
        fit = json.loads(run("DERIVID", path)[0].read_text())
    flight = load_observation(HERE / "flight.csv")
    w, db, phase = np.loadtxt(HERE / "published_model.csv", delimiter=",", skiprows=1).T
    np.testing.assert_allclose(w, flight.omega)
    reference = 10 ** (db / 20) * np.exp(1j * np.deg2rad(phase))
    # Tables 4 and 5. The vertical velocity equation decouples at hover.
    published = StateSpace([[-0.09929]], [[-7.233]], [[0]], [[0]], Hdot=[[1]])
    h = published.frequency(w)[:, 0, 0]
    refit = StateSpace(**fit["model"]).frequency(w)[:, 0, 0]
    band = (w >= 0.2) & (w <= 3)

    # Table 13 coefficients versus Table 16 roots. Use a unity plant to
    # isolate the fitted sensor network from the aircraft model.
    num = [0.1045, 0.1911, 5.970]
    den = [0.08205, 0.2915, 4.554]
    sensor = StateSpace(
        [[-1]],
        [[0]],
        [[0]],
        [[1]],
        sensors=[{"output": 0, "numerator": num, "denominator": den}],
    )
    s = 1j * np.geomspace(4, 10, 80)
    zero, pole = -0.9142 + 7.5023j, -1.7765 + 7.2352j
    reference_sensor = (
        (num[0] / den[0])
        * (s - zero)
        * (s - zero.conjugate())
        / ((s - pole) * (s - pole.conjugate()))
    )
    if plot:
        plot_heave(plot, w, flight.transfer, reference, refit)
    return {
        "figure20_points": len(w),
        "in_band_points": int(sum(band)),
        "published_coefficients_vs_published_curve": errors(h, reference),
        "published_curve_vs_flight_in_band": errors(
            reference[band], flight.transfer[band]
        ),
        "open_refit_vs_flight_in_band": errors(refit[band], flight.transfer[band]),
        "open_refit_vs_published_curve_in_band": errors(refit[band], reference[band]),
        "fitted_Zw": fit["parameters"]["Zw"],
        "fitted_Zcol": fit["parameters"]["Zcol"],
        "table13_sensor_vs_table16_roots": errors(
            sensor.frequency(s.imag)[:, 0, 0], reference_sensor
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path)
    print(json.dumps(compare(parser.parse_args().plot), indent=2))
