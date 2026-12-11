"""Electrome features: descriptors of ongoing plant electrical activity.

The plant-stress literature summarises minutes-long recordings with spectral and complexity
measures and feeds them to classifiers. Each study implements its own version; this module
provides one tested implementation of the common ones.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import signal, stats

from .recording import Recording

__all__ = [
    "DEFAULT_BANDS",
    "psd_slope",
    "band_powers",
    "spectral_entropy",
    "sample_entropy",
    "approximate_entropy",
    "dfa",
    "hjorth",
    "electrome_features",
    "windowed_features",
]

#: Frequency bands in Hz. The first two cover the slow range where most plant signal power
#: sits; the rest are the EEG-style bands used in the electrome literature.
DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "ulf": (0.01, 0.1),
    "vlf": (0.1, 0.5),
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def _welch(x: np.ndarray, fs: float, min_freq: float | None = None):
    n = len(x)
    nperseg = n if min_freq is None else int(min(n, max(16, round(4 * fs / min_freq))))
    nperseg = max(8, min(n, nperseg))
    return signal.welch(x, fs=fs, nperseg=nperseg, detrend="linear", scaling="density")


def psd_slope(
    x: np.ndarray, fs: float, fmin: float | None = None, fmax: float | None = None
) -> float:
    """Exponent beta of a ``1 / f**beta`` fit to the power spectrum.

    White noise gives 0, pink noise 1, Brownian noise 2. Fitted by least squares on
    log-spaced averages of the Welch spectrum between ``fmin`` and ``fmax`` (defaults: four
    cycles per record to 40 % of Nyquist), so that the dense high-frequency bins do not
    dominate the fit.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    fmin = 4 * fs / n if fmin is None else fmin
    fmax = 0.2 * fs if fmax is None else fmax
    fmax = min(fmax, 0.5 * fs * 0.95)
    f, p = signal.welch(x, fs=fs, nperseg=max(8, n // 4), detrend="linear")
    keep = (f >= fmin) & (f <= fmax) & (p > 0)
    if keep.sum() < 4:
        return float("nan")
    f, p = f[keep], p[keep]
    edges = np.logspace(np.log10(f[0]), np.log10(f[-1]), 16)
    which = np.clip(np.digitize(f, edges) - 1, 0, len(edges) - 2)
    lf, lp = [], []
    for b in np.unique(which):
        sel = which == b
        lf.append(np.mean(np.log10(f[sel])))
        lp.append(np.log10(np.mean(p[sel])))
    if len(lf) < 3:
        return float("nan")
    slope = np.polyfit(lf, lp, 1)[0]
    return float(-slope)


def band_powers(
    x: np.ndarray,
    fs: float,
    bands: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Absolute power in each band (units squared), by integrating the Welch spectrum.

    A band is ``nan`` when the record is too short to resolve its lower edge (fewer than two
    cycles) or when it lies above the Nyquist frequency.
    """
    x = np.asarray(x, dtype=float)
    bands = DEFAULT_BANDS if bands is None else bands
    lowest = min(lo for lo, _ in bands.values())
    f, p = _welch(x, fs, min_freq=max(lowest, 2 * fs / len(x)))
    out: dict[str, float] = {}
    df = f[1] - f[0] if len(f) > 1 else 0.0
    for name, (lo, hi) in bands.items():
        if lo >= fs / 2 or len(x) / fs < 2.0 / lo:
            out[name] = float("nan")
            continue
        sel = (f >= lo) & (f < min(hi, fs / 2))
        out[name] = float(np.sum(p[sel]) * df) if sel.any() else float("nan")
    return out


def spectral_entropy(x: np.ndarray, fs: float) -> float:
    """Shannon entropy of the normalised power spectrum, scaled to 0..1.

    Near 1 for white noise, near 0 for a pure tone.
    """
    _, p = signal.welch(np.asarray(x, dtype=float), fs=fs, nperseg=min(len(x), 1024))
    p = p[1:]
    total = p.sum()
    if total <= 0 or len(p) < 2:
        return float("nan")
    p = p / total
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / np.log(len(p)))


def _embed_counts(x: np.ndarray, m: int, r: float, self_match: bool) -> np.ndarray:
    """For each template of length m, the number of templates within Chebyshev distance r."""
    n = len(x) - m + 1
    emb = np.lib.stride_tricks.sliding_window_view(x, m)[:n]
    counts = np.empty(n)
    chunk = max(1, 4_000_000 // max(n * m, 1))
    for s in range(0, n, chunk):
        d = np.max(np.abs(emb[s : s + chunk, None, :] - emb[None, :, :]), axis=2)
        counts[s : s + chunk] = (d <= r).sum(axis=1)
    return counts if self_match else counts - 1


def _prepare_entropy(x: np.ndarray, r: float | None, max_points: int) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=float)
    if len(x) > max_points:
        step = int(np.ceil(len(x) / max_points))
        x = x[::step]
    sd = float(np.std(x))
    return x, (0.2 * sd if r is None else float(r))


def sample_entropy(x: np.ndarray, m: int = 2, r: float | None = None, max_points: int = 2000):
    """Sample entropy (Richman and Moorman 2000). ``r`` defaults to 0.2 standard deviations.

    Lower values mean a more regular, predictable signal. Records longer than ``max_points``
    are decimated by taking every k-th sample, because the cost grows with the square of the
    length; low-pass first if aliasing matters for your signal.
    """
    x, r = _prepare_entropy(x, r, max_points)
    if len(x) < m + 2 or r <= 0:
        return float("nan")
    n = len(x) - m  # use the same number of templates for m and m + 1
    b = _embed_counts(x[: n + m - 1], m, r, self_match=False).sum()
    a = _embed_counts(x[: n + m], m + 1, r, self_match=False).sum()
    if a <= 0 or b <= 0:
        return float("nan")
    return float(-np.log(a / b))


def approximate_entropy(
    x: np.ndarray, m: int = 2, r: float | None = None, max_points: int = 2000
) -> float:
    """Approximate entropy (Pincus 1991), the measure used in most electrome papers."""
    x, r = _prepare_entropy(x, r, max_points)
    if len(x) < m + 2 or r <= 0:
        return float("nan")

    def phi(mm: int) -> float:
        c = _embed_counts(x, mm, r, self_match=True) / (len(x) - mm + 1)
        return float(np.mean(np.log(c)))

    return float(phi(m) - phi(m + 1))


def dfa(x: np.ndarray, min_scale: int = 8, max_scale: int | None = None, n_scales: int = 16):
    """Detrended fluctuation analysis exponent alpha (Peng et al. 1994).

    About 0.5 for white noise, 1.0 for pink noise, 1.5 for Brownian noise.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    max_scale = n // 4 if max_scale is None else max_scale
    if n < 4 * min_scale or max_scale <= min_scale:
        return float("nan")
    profile = np.cumsum(x - x.mean())
    scales = np.unique(
        np.round(np.logspace(np.log10(min_scale), np.log10(max_scale), n_scales)).astype(int)
    )
    flucts = []
    for s in scales:
        n_win = n // s
        segs = profile[: n_win * s].reshape(n_win, s)
        t = np.arange(s) - (s - 1) / 2
        slope = segs @ t / (t @ t)
        resid = segs - segs.mean(axis=1, keepdims=True) - slope[:, None] * t[None, :]
        flucts.append(np.sqrt(np.mean(resid**2)))
    flucts = np.asarray(flucts)
    ok = flucts > 0
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(scales[ok]), np.log(flucts[ok]), 1)[0])


def hjorth(x: np.ndarray) -> tuple[float, float, float]:
    """Hjorth activity (variance), mobility and complexity."""
    x = np.asarray(x, dtype=float)
    dx, ddx = np.diff(x), np.diff(x, n=2)
    v0, v1, v2 = np.var(x), np.var(dx), np.var(ddx)
    if v0 <= 0 or v1 <= 0:
        return float(v0), float("nan"), float("nan")
    mobility = np.sqrt(v1 / v0)
    return float(v0), float(mobility), float(np.sqrt(v2 / v1) / mobility)


def electrome_features(
    x: np.ndarray,
    fs: float,
    bands: Mapping[str, tuple[float, float]] | None = None,
    entropy: bool = True,
) -> dict[str, float]:
    """All features for one channel as a flat dict.

    Keys: ``mean, std, skewness, kurtosis, range, iqr, line_length, zero_crossing_rate,
    hjorth_activity, hjorth_mobility, hjorth_complexity, psd_slope, spectral_entropy,
    dfa_alpha, sample_entropy, approximate_entropy`` plus ``power_<band>`` and
    ``relpower_<band>`` for each band. ``entropy=False`` skips the two slow entropy measures.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("electrome_features takes one channel; use windowed_features")
    if len(x) < 16:
        raise ValueError("need at least 16 samples")
    q75, q25 = np.percentile(x, [75, 25])
    centred = x - np.mean(x)
    activity, mobility, complexity = hjorth(x)
    out = {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "skewness": float(stats.skew(x)),
        "kurtosis": float(stats.kurtosis(x)),
        "range": float(np.ptp(x)),
        "iqr": float(q75 - q25),
        "line_length": float(np.sum(np.abs(np.diff(x))) / (len(x) / fs)),
        "zero_crossing_rate": float(np.sum(np.diff(np.signbit(centred)) != 0) / (len(x) / fs)),
        "hjorth_activity": activity,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "psd_slope": psd_slope(x, fs),
        "spectral_entropy": spectral_entropy(x, fs),
        "dfa_alpha": dfa(x),
    }
    if entropy:
        out["sample_entropy"] = sample_entropy(x)
        out["approximate_entropy"] = approximate_entropy(x)
    powers = band_powers(x, fs, bands)
    total = np.nansum(list(powers.values()))
    for name, value in powers.items():
        out[f"power_{name}"] = value
        out[f"relpower_{name}"] = float(value / total) if total > 0 else float("nan")
    return out


def windowed_features(
    rec: Recording,
    window_s: float = 60.0,
    step_s: float | None = None,
    channel: int | str = 0,
    bands: Mapping[str, tuple[float, float]] | None = None,
    entropy: bool = True,
) -> list[dict[str, float]]:
    """Features in sliding windows: one dict per window, with ``t_start`` and ``t_end``.

    Feed the result to ``pandas.DataFrame`` or a classifier. Windows are ``window_s`` long
    and advance by ``step_s`` (default: no overlap). A trailing partial window is dropped.
    """
    step_s = window_s if step_s is None else step_s
    if window_s <= 0 or step_s <= 0:
        raise ValueError("window_s and step_s must be positive")
    x = rec.data[rec._channel_index(channel)]
    win, step = int(round(window_s * rec.fs)), int(round(step_s * rec.fs))
    rows = []
    for start in range(0, len(x) - win + 1, max(step, 1)):
        row = {"t_start": start / rec.fs, "t_end": (start + win) / rec.fs}
        row.update(electrome_features(x[start : start + win], rec.fs, bands, entropy))
        rows.append(row)
    return rows
