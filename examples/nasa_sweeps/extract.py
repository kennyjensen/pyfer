"""Rebuild the bundled vector transcriptions from the NASA PDF using PyMuPDF."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

PDF_SHA256 = "a2d51d5fc6906dc268e467638a971224815a9b5455f490003e456fb63bda0b29"
HERE = Path(__file__).resolve().parent


def vertices(drawings, first, last):
    segments = [line for path in drawings[first : last + 1] for line in path["items"]]
    if any(line[0] != "l" for line in segments):
        raise ValueError("expected PDF line segments")
    return np.array([p for line in segments for p in line[1:]])


def trace(drawings, first, last):
    points = vertices(drawings, first, last)
    x, indices, counts = np.unique(
        points[:, 0], return_inverse=True, return_counts=True
    )
    return x, np.bincount(indices, weights=points[:, 1]) / counts


def write_history(target, drawings, traces, axis_index, duration, calibrations):
    axis = drawings[axis_index]["rect"]
    channels = []
    for (first, last), (zero, top, max_value) in zip(traces, calibrations, strict=True):
        x, y = trace(drawings, first, last)
        t = duration * (x - axis.x0) / axis.width
        y0 = drawings[zero]["rect"].y0
        units = (y0 - y) * max_value / (y0 - drawings[top]["rect"].y0)
        channels.append((t, units))
    # Use only the interval actually drawn in both panels.
    stop = min(t[-1] for t, _ in channels)
    t = np.arange(int(np.floor((stop + 1e-6) * 50)) + 1) / 50
    t = t[t < duration]
    values = np.column_stack([np.interp(t, axis, values) for axis, values in channels])
    np.savetxt(target, values, fmt="%.7f", header="0.02\nETA Q", comments="")


def diamonds(drawings, start):
    centers = []
    for i in range(start, start + 78):
        p = vertices(drawings, i, i)
        centers.append((p.min(axis=0) + p.max(axis=0)) / 2)
    return np.array(centers).T


def extract(pdf, out):
    import fitz

    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("expected NASA NTRS 20190001862 PDF (see README)")
    out.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf) as doc:
        long, reference, short = [doc[i].get_drawings() for i in (16, 17, 18)]
    write_history(
        out / "long.ct",
        long,
        [(56, 193), (253, 390)],
        11,
        120,
        [(13, 15, 1), (209, 211, 2)],
    )
    write_history(
        out / "short.ct",
        short,
        [(69, 94), (165, 190)],
        12,
        20,
        [(14, 16, 1), (109, 111, 10)],
    )
    x, cy = diamonds(reference, 219)
    x_phase, py = diamonds(reference, 527)
    np.testing.assert_allclose(x_phase, x, atol=0.003)
    axis = reference[22]["rect"]
    omega = 10 ** (-1 + 2 * (x - axis.x0) / axis.width)

    def interpolate(drawings, first, last, x):
        xx, yy = trace(drawings, first, last)
        return np.interp(x, xx, yy)

    def db(y):
        return (
            (axis.y0 - y) * 30 / (reference[21]["rect"].y0 - reference[24]["rect"].y0)
        )

    def phase(y):
        return -150 - (y - 340.8522644) * 150 / (407.2659302 - 340.8522644)

    long_data = np.column_stack(
        [
            omega,
            db(cy),
            phase(py),
            db(interpolate(reference, 86, 89, x)),
            phase(interpolate(reference, 394, 397, x)),
        ]
    )
    np.savetxt(
        out / "long_reference.csv",
        long_data,
        delimiter=",",
        fmt="%.7f",
        comments="",
        header="omega_rad_s,cifer_db,cifer_phase_deg,true_db,true_phase_deg",
    )
    # Sample the solid known-system curves at a uniform logarithmic spacing.
    w = np.geomspace(1, 9.9, 80)
    axis = short[202]["rect"]
    x = axis.x0 + np.log10(w) * axis.width
    ym = interpolate(short, 251, 537, x)
    yp = interpolate(short, 677, 963, x)
    dbs = (
        (short[203]["rect"].y0 - ym)
        * 10
        / (short[203]["rect"].y0 - short[204]["rect"].y0)
    )
    phases = -100 - (yp - short[631]["rect"].y0) * 200 / (
        short[627]["rect"].y0 - short[631]["rect"].y0
    )
    np.savetxt(
        out / "short_reference.csv",
        np.column_stack([w, dbs, phases]),
        delimiter=",",
        fmt="%.7f",
        comments="",
        header="omega_rad_s,true_db,true_phase_deg",
    )
    # Every blue cross in Fig. 14 consists of two strokes.
    marks = []
    for first in (538, 964):
        centers = []
        for i in range(first, first + 46, 2):
            p = vertices(short, i, i + 1)
            centers.append((p.min(axis=0) + p.max(axis=0)) / 2)
        marks.append(np.array(centers).T)
    (x, ym), (xp, yp) = marks
    np.testing.assert_allclose(x, xp, atol=0.003)
    w = 10 ** ((x - axis.x0) / axis.width)
    dbs = (
        (short[203]["rect"].y0 - ym)
        * 10
        / (short[203]["rect"].y0 - short[204]["rect"].y0)
    )
    phases = -100 - (yp - short[631]["rect"].y0) * 200 / (
        short[627]["rect"].y0 - short[631]["rect"].y0
    )
    np.savetxt(
        out / "short_periodogram.csv",
        np.column_stack([w, dbs, phases]),
        delimiter=",",
        fmt="%.7f",
        comments="",
        header="omega_rad_s,periodogram_db,periodogram_phase_deg",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    extract(args.pdf, args.out)
