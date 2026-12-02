"""ASCII response arithmetic, Bode plots, and sampled loop margins."""

import numpy as np

from .exchange import getfr, writefr


def arithmetic(left, op, right, result, *, directory=None):
    """Interpolate on common measured support, preserving left-hand frequency grid."""
    a = getfr(left, directory=directory)
    b = getfr(right, directory=directory)
    w = a[0]
    keep = (w >= b[0][0]) & (w <= b[0][-1])
    if not np.any(keep):
        raise ValueError("responses have no common measured frequencies")
    db, phase = combine_responses(a, b, w[keep], op)
    return writefr(result, w[keep], db, phase, directory=directory)


def combine_responses(a, b, grid, op, scales=(1, 1), powers=(0, 0)):
    operands = []
    for response, scale, power in zip((a, b), scales, powers, strict=True):
        axis = response[0]
        if (
            not np.isfinite(axis).all()
            or np.any(np.diff(axis) <= 0)
            or grid[0] < axis[0]
            or grid[-1] > axis[-1]
        ):
            raise ValueError("arithmetic grid must lie within each ordered response")
        if (
            not np.isfinite(scale)
            or int(power) != power
            or (power < 0 and np.any(grid == 0))
        ):
            raise ValueError("invalid response scale or power of s")
        values = np.interp(grid, axis, response[7] + 1j * response[8])
        operands.append(scale * values * (1j * grid) ** int(power))
    x, y = operands
    operations = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}
    if op not in operations:
        raise ValueError("choose +, -, * or /")
    if op == "/" and np.any(y == 0):
        raise ValueError("zero denominator on requested grid")
    h = operations[op](x, y)
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(abs(h))
    return db, np.rad2deg(np.unwrap(np.angle(h)))


def _crossings(w, y, level, other):
    hits = []
    for i in range(len(w) - 1):
        if y[i] == level or (y[i] - level) * (y[i + 1] - level) < 0:
            f = 0.0 if y[i] == level else (level - y[i]) / (y[i + 1] - y[i])
            hits.append(
                (
                    w[i] * (w[i + 1] / w[i]) ** f,
                    other[i] + f * (other[i + 1] - other[i]),
                )
            )
    if y[-1] == level:
        hits.append((w[-1], other[-1]))
    return hits


def margins(omega, transfer):
    """All linearly interpolated gain and phase crossings on the log-frequency axis."""
    w, h = np.asarray(omega), np.asarray(transfer)
    if (
        w.shape != h.shape
        or w.ndim != 1
        or len(w) < 2
        or np.any(w <= 0)
        or np.any(np.diff(w) <= 0)
        or not np.all(np.isfinite(w))
        or not np.all(np.isfinite(h))
        or np.any(abs(h) == 0)
    ):
        raise ValueError(
            "margins require positive, ordered frequencies and finite nonzero responses"
        )
    db = 20 * np.log10(abs(h))
    phase = np.rad2deg(np.unwrap(np.angle(h)))

    gain = []
    for k in range(
        int(np.ceil((min(phase) + 180) / 360)),
        int(np.floor((max(phase) + 180) / 360)) + 1,
    ):
        gain.extend(
            (freq, -mag) for freq, mag in _crossings(w, phase, -180 + 360 * k, db)
        )
    pm = [(freq, 180 - ((-angle) % 360)) for freq, angle in _crossings(w, db, 0, phase)]
    return {"gain_margins_db": sorted(gain), "phase_margins_deg": pm}


def qplot(names, output, *, directory=None):
    """Save magnitude, phase and magnitude-squared coherence for named responses."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 7), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for name in names:
        w, db, phase, coh, *_ = getfr(name, directory=directory)
        for ax, values in zip(axes, [db, phase, coh]):
            ax.semilogx(w, values, label=name)
    for ax, label in zip(axes, ["Magnitude (dB)", "Phase (deg)", "Coherence"]):
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.25)
    axes[0].legend()
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xlabel("Frequency (rad/s)")
    fig.savefig(output, dpi=150)


def plot_arrays(names, arrays, target, *, directory=None):
    """Overlay up to five selected response arrays for utility 36."""
    from pathlib import Path

    from matplotlib.figure import Figure

    fields = {
        "mag": (1, "Magnitude (dB)"),
        "pha": (2, "Phase (deg)"),
        "coh": (3, "Coherence"),
        "gxx": (4, "Input PSD / Hz"),
        "gyy": (5, "Output PSD / Hz"),
        "gxy": (6, "Cross-power modulus / Hz"),
        "real": (7, "Real transfer"),
        "imag": (8, "Imaginary transfer"),
        "err": (9, "Fractional random error"),
    }
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    labels = []
    for name, key in zip(names, arrays, strict=True):
        if key.lower() not in fields:
            raise ValueError("select an array from " + ", ".join(fields))
        index, label = fields[key.lower()]
        values = getfr(name, directory=directory)
        ax.semilogx(values[0], values[index], label=f"{name} · {label}")
        labels.append(label)
    ax.set_xlabel("Frequency (rad/s)")
    if len(set(labels)) == 1:
        ax.set_ylabel(labels[0])
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def rms(omega, density, band=None, power=0):
    """Integrate a one-sided PSD expressed per Hz over a rad/s interval."""
    from scipy.integrate import trapezoid

    w, density = np.asarray(omega), np.asarray(density)
    if (
        w.shape != density.shape
        or w.ndim != 1
        or len(w) < 2
        or np.any(np.diff(w) <= 0)
        or not np.all(np.isfinite(w))
        or not np.all(np.isfinite(density))
        or np.any(density < 0)
    ):
        raise ValueError(
            "RMS needs an ordered grid with nonnegative finite spectral densities"
        )
    lo, hi = (w[0], w[-1]) if band is None else band
    if not w[0] <= lo < hi <= w[-1]:
        raise ValueError("RMS band must lie within measured support")
    grid = np.r_[lo, w[(w > lo) & (w < hi)], hi]
    psd = np.interp(grid, w, density) * grid ** (2 * power)
    mean_square = trapezoid(psd, x=grid / (2 * np.pi))
    return float(mean_square), float(np.sqrt(mean_square))


def bandwidth(omega, db, phase_deg):
    """Return measured -135°, -180°, and 6 dB crossings and phase delay.

    Use the phase branch of the supplied angular response. Interpolation is
    linear in log frequency. Delay is defined only when 2*w180 is measured.
    """
    w, mag, phase = (np.asarray(x, float) for x in (omega, db, phase_deg))
    if (
        w.ndim != 1
        or len(w) < 2
        or w.shape != mag.shape
        or w.shape != phase.shape
        or any(not np.all(np.isfinite(x)) for x in (w, mag, phase))
        or np.any(w <= 0)
        or np.any(np.diff(w) <= 0)
    ):
        raise ValueError(
            "bandwidth requires a positive ordered grid and finite magnitude and phase"
        )
    phase = np.rad2deg(np.unwrap(np.deg2rad(phase)))
    # Preserve exact crossings at sampled levels after unwrapping.
    for level in (-135.0, -180.0):
        phase[np.isclose(phase, level, atol=1e-9, rtol=0)] = level
    phase_bw = [f for f, _ in _crossings(w, phase, -135, mag)]
    critical = []
    for freq, amp in _crossings(w, phase, -180, mag):
        gain_bw = [f for f, _ in _crossings(w, mag, amp + 6, phase) if f < freq]
        delay = None
        if 2 * freq <= w[-1]:
            p2 = np.interp(np.log(2 * freq), np.log(w), phase)
            delay = float(np.deg2rad(-180 - p2) / (2 * freq))
        critical.append(
            {
                "omega_180": freq,
                "magnitude_db": amp,
                "gain_bandwidth_rad_s": gain_bw,
                "phase_delay_s": delay,
            }
        )
    return {"phase_bandwidth_rad_s": phase_bw, "phase_crossings": critical}
