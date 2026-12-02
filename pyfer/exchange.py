"""CIFER-MATLAB getfr and writefr conventions with an ASCII response store."""

import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import session


@contextmanager
def destination(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _path(name, directory):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("invalid response name")
    return (Path(directory) if directory is not None else session.results()) / (
        name + ".txt"
    )


def response_columns(stream):
    rows = (
        line.replace("D", "E").replace("d", "e").replace(",", " ") for line in stream
    )
    table = np.loadtxt(rows, ndmin=2)
    if table.shape[1] != 10:
        raise ValueError("expected ten response columns")
    return tuple(table.T)


def getfr(name, *, directory=None):
    with _path(name, directory).open() as stream:
        stream.readline()
        return response_columns(stream)


def writefr(name, frq, mag, *arrays, directory=None):
    return write_response_file(_path(name, directory), name, frq, mag, *arrays)


def write_response_file(path, description, frq, mag, *arrays):
    if "\n" in description or "\r" in description:
        raise ValueError("response description must be a single line")
    if len(arrays) > 8:
        raise ValueError("at most ten data columns")
    columns = [np.asarray(a, float) for a in (frq, mag, *arrays)]
    omega = columns[0]
    if (
        omega.ndim != 1
        or not omega.size
        or np.any(np.diff(omega) <= 0)
        or not np.all(np.isfinite(omega))
    ):
        raise ValueError("frequency must be a finite increasing vector")
    if any(v.shape != omega.shape for v in columns):
        raise ValueError("all arrays must have the same shape")
    phase = columns[2] if len(columns) > 2 else np.zeros_like(omega)
    h = 10 ** (columns[1] / 20) * np.exp(1j * np.deg2rad(phase))
    unknown = np.full_like(omega, np.nan)
    defaults = [
        omega,
        columns[1],
        phase,
        unknown,
        unknown,
        unknown,
        unknown,
        h.real,
        h.imag,
        unknown,
    ]
    defaults[: len(columns)] = columns
    with destination(path) as tmp, tmp.open("w") as stream:
        print(description, file=stream)
        np.savetxt(stream, np.column_stack(defaults))
    return path
