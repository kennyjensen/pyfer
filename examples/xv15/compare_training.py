"""Run the training case and report discrepancies against printed CIFER results.

Requires THLOC with flight 150 events 883 and 884. Optional --reference
compares every matching ten-column ASCII response in an export directory.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pyfer import getfr, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", type=Path, default=Path(__file__).with_name("XVLATSWP.json")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    paths = []
    for stage in ("FRESPID", "MISOSA", "COMPOSITE"):
        paths.extend(run(stage, args.case))
    output = paths[0].parent
    name = "XVLATSWP_FRE_A0000_AIL_P"
    w, db, phase, *_ = getfr(name, directory=output)
    print("A-window comparison with published cifhq output (computed / published)")
    for label, value, expected in [
        ("points", len(w), 923),
        ("first rad/s", w[0], 0.13963),
        ("last rad/s", w[-1], 31.41590),
        ("first dB", db[0], -34.5106),
        ("last dB", db[-1], -39.9538),
        ("first phase deg", phase[0], 2.6104),
        ("last phase deg", phase[-1], 96.0240),
    ]:
        print(f"{label:16s} {value:11.5f} / {expected:.5f}")
    if args.reference:
        rows = []
        for path in paths:
            ref_file = args.reference / path.name
            if not ref_file.exists():
                continue
            ref, actual = (
                getfr(path.stem, directory=d) for d in [args.reference, output]
            )
            grid = actual[0]
            keep = (grid >= min(ref[0])) & (grid <= max(ref[0]))
            estimate = (actual[7] + 1j * actual[8])[keep]
            original = np.interp(grid[keep], ref[0], ref[7] + 1j * ref[8])
            valid = (
                np.isfinite(estimate)
                & np.isfinite(original)
                & (abs(estimate) > 0)
                & (abs(original) > 0)
            )
            if not np.any(valid):
                raise ValueError(f"no comparable bins for {path.stem}")
            ratio = estimate[valid] / original[valid]
            rows.append(
                {
                    "response": path.stem,
                    "points": int(valid.sum()),
                    "rms_db": float(np.sqrt(np.mean((20 * np.log10(abs(ratio))) ** 2))),
                    "rms_deg": float(np.sqrt(np.mean(np.angle(ratio, deg=True) ** 2))),
                }
            )
        if not rows:
            raise ValueError("no matching response filenames")
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
