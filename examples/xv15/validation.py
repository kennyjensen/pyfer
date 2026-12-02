"""Reproduce the flight-figure comparison. Run from an installed source checkout."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from pyfer import StateSpace, load_observation, read_history, run, verify

root = Path(__file__).resolve().parent
case = root / "hover.json"
fitted = json.loads(run("NAVFIT", case)[0].read_text())
run("DERIVID", case)
step = json.loads(run("VERIFY", case)[0].read_text())
run("FRESPID", root / "roll.json")
roll = load_observation(run("COMPOSITE", root / "roll.json")[0])
obs = load_observation(root / "yaw_frequency.csv")
hist = read_history(root / "rudder_step.ct")
reference = StateSpace([[-0.102]], [[0.619]], [[1]], [[0]], Tau=[[0.021]])
nasa_step, nasa_rmse = verify(reference, hist, ["RUD"], ["R"])
w = obs.omega
s = 1j * w
fitted_h = (
    np.polyval(fitted["numerator"], s)
    / np.polyval(fitted["denominator"], s)
    * np.exp(-s * fitted["delay"])
)
nasa_h = reference.frequency(w)[:, 0, 0]
fig = Figure(figsize=(10, 7.3), layout="constrained")
axes = fig.subplots(2, 2)
for ax, transform, label in [
    (axes[0, 0], lambda h: 20 * np.log10(abs(h)), "Magnitude (dB)"),
    (axes[0, 1], lambda h: np.angle(h, deg=True), "Phase (deg)"),
]:
    ax.semilogx(
        w, transform(obs.transfer), ".", color="#23282a", ms=4, label="Flight trace"
    )
    ax.semilogx(w, transform(fitted_h), color="#067589", label="Pyfer fit")
    ax.semilogx(w, transform(nasa_h), "--", color="#a94f29", label="NASA Eq. 4.2")
    ax.set(xlabel="Frequency (rad/s)", ylabel=label)
axes[0, 0].set_title("Hover yaw rate / rudder")
axes[0, 1].set_title("Hover yaw rate / rudder")
axes[0, 0].legend(frameon=False, fontsize=9)
ax = axes[1, 0]
t = np.arange(len(hist.data)) * hist.dt
ax.plot(t, hist.channels(["R"]), "k.", ms=3, label="Flight trace")
ax.plot(t, step["prediction"], color="#067589", label="Pyfer fit")
ax.plot(t, nasa_step, "--", color="#a94f29", label="NASA Eq. 4.2")
ax.set(xlabel="Time (s)", ylabel="Yaw rate (deg/s)", title="Independent rudder step")
ax = axes[1, 1]
ax.semilogx(
    roll.omega,
    20 * np.log10(abs(roll.transfer)),
    color="#067589",
    label="Pyfer sweep estimate",
)
ax.semilogx(
    [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1],
    [3.5, 8.5, 12, 12, 12, 11.5, 10],
    "ko",
    ms=4,
    label="NASA Fig. 4.8",
)
ax.set(
    xlabel="Frequency (rad/s)",
    ylabel="Magnitude (dB)",
    title="Hover roll rate / negative aileron",
)
ax.legend(frameon=False, fontsize=9)
for ax in axes.flat:
    ax.grid(which="both", alpha=0.22)
fig.suptitle("XV-15 hover flight-data comparisons", fontsize=16)
fig.savefig(root / "results/validation.png", dpi=160)
print(f"Fit: {fitted}")
print(
    f"Step RMSE in deg/s: Pyfer {step['rmse'][0]:.3f}, NASA model {nasa_rmse[0]:.3f}"
)
