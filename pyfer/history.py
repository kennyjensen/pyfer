"""Time-history exchange formats described in the WINTEL 4.2 manual, §1.2."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass
class History:
    dt: float
    names: tuple
    data: np.ndarray

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=float)
        self.names = tuple(self.names)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("sampling period must be finite and positive")
        if self.data.ndim != 2 or self.data.shape[1] != len(self.names):
            raise ValueError("one data column required per channel name")
        if self.data.shape[0] < 2 or not np.all(np.isfinite(self.data)):
            raise ValueError("at least two finite samples per channel required")
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("channel names must be nonempty and unique")

    def channels(self, names):
        return self.data[:, [self.names.index(n) for n in names]]


def period(time):
    steps = np.diff(time)
    if not steps.size:
        raise ValueError("time requires at least two samples")
    dt = steps.mean()
    if dt <= 0 or not np.allclose(steps, dt, rtol=0.02, atol=0):
        raise ValueError("time steps differ by more than 2% from the mean")
    return dt


def read_history(path, kind="CIFERTEXT", dt=None):
    kind = kind.upper()
    if kind == "MAT":
        variables = loadmat(path, squeeze_me=True)
        time = variables["time"]
        names = [
            n
            for n, v in variables.items()
            if not n.startswith("__")
            and isinstance(v, np.ndarray)
            and v.shape == time.shape
        ]
        if time.ndim != 1:
            raise ValueError("MAT time must be a vector")
        return History(
            period(time), names, np.column_stack([variables[n] for n in names])
        )
    with open(path, encoding="utf-8-sig") as stream:
        if kind == "CIFERTEXT":
            dt = float(stream.readline().strip())
        elif kind == "CTDIF":
            for _ in range(3):
                stream.readline()
        else:
            raise ValueError(f"unknown history format {kind}")
        names = stream.readline().replace(",", " ").split()
        rows = (
            line.replace(",", " ").replace("D", "E").replace("d", "e")
            for line in stream
        )
        data = np.loadtxt(rows, ndmin=2)
    if dt is None:
        dt = period(data[:, [n.lower() for n in names].index("time")])
    return History(dt, names, data)


def read_type1(path):
    """One Fortran sequential REAL*4 value per record, 4-byte record markers."""
    raw = Path(path).read_bytes()
    for endian in ("<", ">"):
        dtype = np.dtype(
            [("start", endian + "i4"), ("value", endian + "f4"), ("end", endian + "i4")]
        )
        if raw and len(raw) % dtype.itemsize == 0:
            rows = np.frombuffer(raw, dtype)
            if np.all(rows["start"] == 4) and np.all(rows["end"] == 4):
                return rows["value"].astype(float)
    raise ValueError(f"invalid Type 1 record in {path}")
