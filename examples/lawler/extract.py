"""Transcribe Figure 20 (right column) from the authors' original vector PDF."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHA256 = "99fbed0a2b576a32b4378e71053d3b27a5d1c553a3c55059ed17aec641840c89"


def strokes(drawing):
    """Split the vector drawing into strokes, sampling curved portions in page units."""
    runs = []
    for kind, *points in drawing["items"]:
        points = np.asarray(points)
        if not runs or not np.array_equal(runs[-1][-1], points[0]):
            runs.append([points[0]])
        if kind == "c":
            t = np.linspace(0, 1, 41)[1:, None]
            a, b, c, d = points
            runs[-1].extend(
                (1 - t) ** 3 * a
                + 3 * (1 - t) ** 2 * t * b
                + 3 * (1 - t) * t**2 * c
                + t**3 * d
            )
        elif kind == "l":
            runs[-1].append(points[-1])
        else:
            raise ValueError(f"unexpected drawing element {kind}")
    return [np.array(run) for run in runs]


def extract(pdf, output):
    import fitz

    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SHA256:
        raise ValueError("the drawing coordinates refer to the PDF in the README")
    with fitz.open(pdf) as document:
        drawings = document[25].get_drawings()
    mag, phase, coh = [strokes(d) for d in drawings[3:6]]
    # The flight coherence trace retains all 20 plotted sample abscissae.
    # Omit the two endpoints where a dotted model stroke can end in a gap.
    x = coh[31][1:-1, 0]
    w = 10 ** (-1 + 2 * (x - 316.089) / (513.337 - 316.089))

    def sample(lines, y0, scale):
        xy = np.concatenate(lines)
        return (y0 - np.interp(x, xy[:, 0], xy[:, 1])) * scale

    # Central solid strokes are flight data. The first pass of the short
    # dashes is the quasi-steady model. Offset passes thicken each stroke.
    flight_db = sample(mag[24:25], 449.237, 20 / 20.785)
    flight_phase = -180 + sample(phase[27:28], 505.809, 90 / 20.785)
    coherence = 0.2 + sample(coh[31:32], 624.731, 0.2 / 15.588)
    model_db = sample(mag[147:221], 449.237, 20 / 20.785)
    model_phase = -180 + sample(phase[150:224], 505.809, 90 / 20.785)
    output.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        output / "flight.csv",
        np.c_[w, flight_db, flight_phase, coherence],
        delimiter=",",
        fmt="%.8g",
        comments="",
        header="omega_rad_s,magnitude_db,phase_deg,coherence",
    )
    np.savetxt(
        output / "published_model.csv",
        np.c_[w, model_db, model_phase],
        delimiter=",",
        fmt="%.8g",
        comments="",
        header="omega_rad_s,magnitude_db,phase_deg",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    extract(args.pdf, args.output)
