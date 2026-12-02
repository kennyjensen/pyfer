"""Continuous-time sensor transfer functions on individual response paths."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, signal


@dataclass(frozen=True)
class Sensor:
    numerator: tuple = (1.0,)
    denominator: tuple = (1.0,)

    def __post_init__(self):
        for name in ("numerator", "denominator"):
            p = np.asarray(getattr(self, name), float)
            if p.ndim != 1 or not p.size or not np.isfinite(p).all():
                raise ValueError(f"invalid sensor {name}")
            p = np.trim_zeros(p, "f")
            if name == "denominator" and not p.size:
                raise ValueError("sensor denominator is zero")
            object.__setattr__(self, name, tuple(p) or (0.0,))

    def equivalent(self, other):
        if self == other:
            return True
        left = np.polymul(self.numerator, other.denominator)
        right = np.polymul(other.numerator, self.denominator)
        return left.shape == right.shape and np.allclose(
            left, right, atol=0, rtol=1e-12
        )

    def frequency(self, s):
        return np.polyval(self.numerator, s) / np.polyval(self.denominator, s)


IDENTITY = Sensor()


class Sensors:
    """An output-wide filter can be overridden for an individual control path."""

    def __init__(self, records, shape):
        self.shape = shape
        self.filters = {}
        for rec in records:
            output, control = rec["output"], rec.get("control")
            for index, limit in [(output, shape[0]), (control, shape[1])]:
                if index is not None and (
                    type(index) is not int or not 0 <= index < limit
                ):
                    raise ValueError("sensor path index out of range")
            if output is None or (output, control) in self.filters:
                raise ValueError("missing or duplicate sensor path")
            if set(rec) - {"output", "control", "numerator", "denominator"}:
                raise ValueError("unknown sensor field")
            self.filters[output, control] = Sensor(rec["numerator"], rec["denominator"])

    def records(self):
        return [
            dict(
                output=o,
                **({"control": i} if i is not None else {}),
                numerator=list(f.numerator),
                denominator=list(f.denominator),
            )
            for (o, i), f in self.filters.items()
        ]

    def path(self, o, i):
        return self.filters.get((o, i), self.filters.get((o, None), IDENTITY))

    def column(self, control):
        if control is not None:
            return [self.path(o, control) for o in range(self.shape[0])]
        result = []
        for o in range(self.shape[0]):
            common = self.filters.get((o, None))
            if common is None:
                common = self.path(o, 0)
                if any(
                    not common.equivalent(self.path(o, i))
                    for i in range(1, self.shape[1])
                ):
                    raise ValueError(
                        f"specify an output-wide sensor for autonomous response of observer {o}"
                    )
            result.append(common)
        return result


def instrumented_system(a, b, c, d, filters):
    """Cascade each observer with its filter, retaining the physical states first."""
    ablocks = [a]
    bblocks = [b]
    additions = []
    direct_c = c.copy()
    direct_d = d.copy()
    for row, f in enumerate(filters):
        if not any(f.numerator):
            direct_c[row] = 0
            direct_d[row] = 0
            continue
        if len(f.denominator) == 1 and len(f.numerator) == 1:
            gain = f.numerator[0] / f.denominator[0]
            direct_c[row] *= gain
            direct_d[row] *= gain
            continue
        # Divide only improper filters. A differentiating sensor is causal on
        # a strictly proper plant path if the combined path is still proper.
        num = f.numerator
        if len(num) > len(f.denominator):
            quotient, num = np.polydiv(num, f.denominator)
            qc = quotient[0] * c[row]
            qd = quotient[0] * d[row]
            for coefficient in quotient[1:]:
                if np.any(qd):
                    raise ValueError(
                        "time verification requires a proper combined plant/sensor path"
                    )
                qd = qc @ b + coefficient * d[row]
                qc = qc @ a + coefficient * c[row]
            direct_c[row], direct_d[row] = qc, qd
            if not np.any(num):
                continue
        else:
            direct_c[row] = 0
            direct_d[row] = 0
        af, bf, cf, df = signal.tf2ss(num, f.denominator)
        ablocks.append(af)
        bblocks.append(bf @ d[row : row + 1])
        additions.append((row, bf @ c[row : row + 1], cf[0]))
        direct_c[row] += df.item() * c[row]
        direct_d[row] += df.item() * d[row]
    if not additions:
        return a, b, direct_c, direct_d
    augmented = linalg.block_diag(*ablocks)
    measured = np.zeros((len(c), len(augmented)))
    measured[:, : len(a)] = direct_c
    start = len(a)
    for row, coupling, coefficients in additions:
        stop = start + len(coefficients)
        augmented[start:stop, : len(a)] = coupling
        measured[row, start:stop] = coefficients
        start = stop
    return augmented, np.vstack(bblocks), measured, direct_d
