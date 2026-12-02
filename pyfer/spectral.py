"""Hann-window spectral estimates, conditional spectra and window combination."""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, signal


@dataclass
class Response:
    omega: np.ndarray
    gxx: np.ndarray
    gyy: np.ndarray
    gxy: np.ndarray  # conjugate(input) * output
    averages: np.ndarray

    @property
    def transfer(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.gxy / self.gxx

    @property
    def coherence(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.clip(abs(self.gxy) ** 2 / (self.gxx * self.gyy), 0, 1)

    @property
    def error(self):
        c = self.coherence
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sqrt((1 - c) / (2 * self.averages * c))

    def save(self, path, description):
        h = self.transfer
        with np.errstate(divide="ignore"):
            db = 20 * np.log10(abs(h))
        phase = np.angle(h)
        valid = np.isfinite(phase)
        phase[valid] = np.unwrap(phase[valid])
        columns = [
            self.omega,
            db,
            np.rad2deg(phase),
            self.coherence,
            self.gxx,
            self.gyy,
            abs(self.gxy),
            h.real,
            h.imag,
            self.error,
        ]
        np.savetxt(path, np.column_stack(columns), header=description, comments="")


@dataclass
class Spectrum:
    omega: np.ndarray
    matrix: np.ndarray
    averages: float


def frespid(records, dt, window, overlap=0.5, band=None, points=256):
    """records is a sequence of sample-by-channel arrays. Band is in rad/s."""
    if not np.isfinite(dt) or dt <= 0 or not 0 <= overlap < 1:
        raise ValueError("invalid sampling period or overlap")
    length = round(window / dt)
    if length < 4:
        raise ValueError("window needs at least four samples")
    hop = max(1, round(length * (1 - overlap)))
    records = [np.asarray(r, dtype=float) for r in records]
    if not records or any(
        r.ndim != 2 or r.shape[1] != records[0].shape[1] or not np.all(np.isfinite(r))
        for r in records
    ):
        raise ValueError("expected finite time records with common channel count")
    data = np.concatenate([signal.detrend(r, axis=0) for r in records])
    if len(data) < length:
        raise ValueError("record is shorter than one spectral window")
    # Complete the final overlapping window at the detrended trim value
    # (Tischler & Remple, sec. 7.5.3). Otherwise late sweep data are lost.
    padding = (length - len(data)) % hop
    if padding:
        data = np.pad(data, ((0, padding), (0, 0)))
    count = 1 + (len(data) - length) // hop
    if count < 2:
        raise ValueError("at least two overlapping windows required")
    taper = signal.windows.hann(length, sym=False)
    if band is None:
        freq = np.fft.rfftfreq(length, dt)[1:]
    else:
        lo, hi = np.asarray(band) / (2 * np.pi)
        if not 0 < lo < hi <= 0.5 / dt or points < 2:
            raise ValueError(
                "positive increasing frequency band below Nyquist required"
            )
        freq = np.linspace(lo, hi, points)
        transform = signal.ZoomFFT(length, [lo, hi], m=points, fs=1 / dt, endpoint=True)
    matrix = np.zeros((len(freq), data.shape[1], data.shape[1]), complex)
    for start in range(0, len(data) - length + 1, hop):
        block = data[start : start + length] * taper[:, None]
        z = (
            transform(block, axis=0)
            if band is not None
            else np.fft.rfft(block, axis=0)[1:]
        )
        matrix += z.conj()[:, :, None] * z[:, None, :]
    scale = np.full(len(freq), 2 * dt / (count * np.dot(taper, taper)))
    scale[np.isclose(freq, 0.5 / dt, atol=0, rtol=1e-14)] *= 0.5
    # Welch effective independent averages, including finite-record edge effects.
    correction = 1.0
    for lag in range(hop, min(length, count * hop), hop):
        corr = np.dot(taper[:-lag], taper[lag:]) / np.dot(taper, taper)
        correction += 2 * (1 - lag / (hop * count)) * corr**2
    return Spectrum(2 * np.pi * freq, matrix * scale[:, None, None], count / correction)


def misosa(spectrum, control, observer, condition=()):
    """Schur complement of secondary controls. Singular bins are undefined."""
    pair = [control, observer]
    matrix = spectrum.matrix
    reduced = matrix[:, pair][:, :, pair].copy()
    if len(condition):
        if (
            control in condition
            or observer in condition
            or len(set(condition)) != len(condition)
        ):
            raise ValueError(
                "conditioning channels must be distinct from target channels"
            )
        other = matrix[:, condition][:, :, condition]
        cross = matrix[:, pair][:, :, condition]
        valid = np.linalg.cond(other) < 1e12
        reduced[~valid] = np.nan
        reduced[valid] -= cross[valid] @ np.linalg.solve(
            other[valid], cross[valid].conj().swapaxes(1, 2)
        )
        # A primary input fully explained by secondary inputs is unidentifiable.
        weak = reduced[:, 0, 0].real <= matrix[:, control, control].real * 1e-12
        reduced[weak] = np.nan
    return Response(
        spectrum.omega,
        reduced[:, 0, 0].real,
        reduced[:, 1, 1].real,
        reduced[:, 0, 1],
        np.full(len(matrix), spectrum.averages),
    )


def _combine_bin(rows):
    xx, yy, re, im, count = rows.T
    coh = np.clip((re**2 + im**2) / (xx * yy), 0, 1)
    # Eq. 17, fourth inverse power of relative random error. At unity
    # coherence the shared floor retains weighting by window length.
    precision = count * coh / np.maximum(1 - coh, 1e-8)
    if len(rows) == 1 or not np.any(precision):
        return np.mean(rows, axis=0)
    weights = (precision / precision.max()) ** 2
    mean = np.average(rows, axis=0, weights=weights)
    if (
        np.allclose(coh, 1)
        and np.allclose(rows[:, 0], rows[:, 1])
        and np.allclose(re, xx)
        and np.all(im == 0)
    ):
        return mean
    # The weighted sum of squared distances differs from the distance
    # to the weighted mean only by a parameter-independent constant.
    targets = np.average(np.column_stack([rows[:, :4], coh]), axis=0, weights=weights)
    norms = np.average(np.column_stack([rows[:, :4], coh]), axis=0, weights=weights**2)
    cross_scale = np.sqrt(norms[0] * norms[1])
    norms[2:4] = np.maximum(abs(norms[2:4]), 1e-6 * cross_scale)
    norms[4] = max(norms[4], 1e-10) / np.sqrt(5)

    def values(params):
        x, y, c, angle = params
        x, y = x * mean[0], y * mean[1]
        xy = np.sqrt(x * y * c) * np.exp(1j * angle)
        return np.array([x, y, xy.real, xy.imag, c])

    guess = [
        1.0,
        1.0,
        np.clip((mean[2] ** 2 + mean[3] ** 2) / (mean[0] * mean[1]), 0, 1),
        np.arctan2(mean[3], mean[2]),
    ]
    fit = optimize.least_squares(
        lambda p: (values(p) - targets) / norms,
        guess,
        bounds=([0, 0, 0, -np.inf], [np.inf, np.inf, 1, np.inf]),
    )
    if not fit.success:
        raise RuntimeError(f"composite spectral fit failed: {fit.message}")
    return np.r_[values(fit.x)[:4], mean[4]]


def composite(responses):
    """Combine window spectra with the Tischler coherence-consistency objective."""
    if not responses:
        raise ValueError("at least one response required")
    omega = np.unique(np.concatenate([r.omega for r in responses]))
    spectra = []
    for r in responses:
        columns = (r.gxx, r.gyy, r.gxy.real, r.gxy.imag, r.averages)
        spectra.append(
            np.column_stack(
                [
                    np.interp(omega, r.omega, v, left=np.nan, right=np.nan)
                    for v in columns
                ]
            )
        )
    combined = np.full((len(omega), 5), np.nan)
    for i, rows in enumerate(np.swapaxes(spectra, 0, 1)):
        valid = np.all(np.isfinite(rows), axis=1) & (rows[:, 0] > 0) & (rows[:, 1] > 0)
        if np.any(valid):
            combined[i] = _combine_bin(rows[valid])
    xx, yy, re, im, count = combined.T
    return Response(omega, xx, yy, re + 1j * im, count)
