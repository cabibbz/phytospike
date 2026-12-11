"""Signal conditioning for slow biopotentials.

Plant signals live far below the bands most biosignal tools assume: action potentials last
from about a second (Venus flytrap) to tens of seconds, and wound-induced slow waves last
minutes. Electrode drift overlaps the band of interest, so the helpers here favour robust
baseline estimates over plain high-pass filters, which distort slow events.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import ndimage, signal

__all__ = [
    "resample",
    "lowpass",
    "gaussian_lowpass",
    "highpass",
    "notch",
    "rolling_median",
    "smooth_baseline",
    "robust_baseline",
    "excursion_mask",
    "baseline",
    "robust_sigma",
]


def robust_sigma(x: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """Standard deviation estimated from the median absolute deviation.

    Unlike ``np.std`` this is barely moved by sparse large events, which makes it a usable
    noise estimate on recordings that contain the responses being detected.
    """
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x, axis=axis, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=axis)
    return 1.4826 * mad


def resample(x: np.ndarray, fs: float, fs_new: float) -> np.ndarray:
    """Resample along the last axis from ``fs`` to ``fs_new`` with anti-aliasing."""
    if fs_new <= 0:
        raise ValueError("fs_new must be positive")
    x = np.asarray(x, dtype=float)
    if np.isclose(fs, fs_new):
        return x.copy()
    ratio = Fraction(fs_new / fs).limit_denominator(1000)
    if ratio.numerator == 0:
        raise ValueError(f"cannot resample from {fs} Hz to {fs_new} Hz")
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=-1, padtype="line")


def _check_cutoff(fs: float, cutoff_hz: float) -> None:
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError(f"cutoff {cutoff_hz} Hz must lie between 0 and Nyquist ({fs / 2} Hz)")


def _filtfilt(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    padlen = min(3 * (2 * len(sos) + 1), x.shape[-1] - 1)
    return signal.sosfiltfilt(sos, x, axis=-1, padlen=max(padlen, 0))


def lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass."""
    _check_cutoff(fs, cutoff_hz)
    return _filtfilt(signal.butter(order, cutoff_hz, btype="low", fs=fs, output="sos"), x)


def gaussian_lowpass(x: np.ndarray, fs: float, cutoff_hz: float) -> np.ndarray:
    """Gaussian low-pass with its -3 dB point at ``cutoff_hz``.

    A Gaussian kernel never rings: it cannot create an overshoot or an opposite-polarity
    lobe next to a sharp event, which a Butterworth filter does at the per-cent level. The
    detector smooths with this so that such lobes are not mistaken for biphasic events.
    """
    _check_cutoff(fs, cutoff_hz)
    sigma_samples = np.sqrt(np.log(2.0)) / (2.0 * np.pi * cutoff_hz) * fs
    return ndimage.gaussian_filter1d(
        np.asarray(x, dtype=float), sigma_samples, axis=-1, mode="nearest"
    )


def highpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth high-pass. Distorts events slower than ``1 / cutoff_hz``."""
    _check_cutoff(fs, cutoff_hz)
    return _filtfilt(signal.butter(order, cutoff_hz, btype="high", fs=fs, output="sos"), x)


def notch(x: np.ndarray, fs: float, freq_hz: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Zero-phase notch for mains interference. A no-op when ``freq_hz`` is above Nyquist."""
    x = np.asarray(x, dtype=float)
    if freq_hz >= fs / 2:
        return x.copy()
    b, a = signal.iirnotch(freq_hz, q, fs=fs)
    sos = signal.tf2sos(b, a)
    return _filtfilt(sos, x)


def rolling_median(x: np.ndarray, fs: float, window_s: float, max_points: int = 201) -> np.ndarray:
    """Rolling median along the last axis.

    A long median window on a densely sampled signal is slow, so the signal is block-averaged
    until the window spans at most ``max_points`` samples, filtered, and interpolated back.
    The result is a smooth baseline that ignores excursions shorter than about half the window.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    if n == 0:
        return x.copy()
    win = int(round(window_s * fs))
    if win >= n:
        return np.broadcast_to(np.median(x, axis=-1, keepdims=True), x.shape).copy()
    if win < 3:
        return x.copy()
    step = max(1, int(np.ceil(win / max_points)))
    if step > 1:
        n_blocks = int(np.ceil(n / step))
        pad = n_blocks * step - n
        xp = np.concatenate([x, np.repeat(x[..., -1:], pad, axis=-1)], axis=-1) if pad else x
        coarse = xp.reshape(*x.shape[:-1], n_blocks, step).mean(axis=-1)
    else:
        coarse = x
    size = max(3, int(round(win / step)) | 1)
    size = min(size, coarse.shape[-1] | 1)
    footprint = [1] * (coarse.ndim - 1) + [size]
    filt = ndimage.median_filter(coarse, size=footprint, mode="nearest")
    if step == 1:
        return filt
    flat = filt.reshape(-1, filt.shape[-1])
    return np.stack([_upsample(row, step, n) for row in flat]).reshape(x.shape)


def _local_quadratic(x: np.ndarray, w: np.ndarray, half: int) -> np.ndarray:
    """Weighted local quadratic regression of ``x`` evaluated at every sample.

    ``w`` holds a weight per sample (0 excludes it). The window is ``2 * half + 1`` samples
    and is simply truncated at the ends of the record. Samples with zero weight that have
    too little support on one side, where a quadratic would extrapolate, are filled by
    linear interpolation of the fitted values around them.
    """
    m = len(x)
    if m < 5:
        mean = np.average(x, weights=w) if np.sum(w) > 0 else float(np.mean(x))
        return np.full(m, mean)
    half = int(max(2, min(half, (m - 1) // 2)))
    u = np.arange(-half, half + 1) / half
    xw = x * w

    def moment(v: np.ndarray, k: int) -> np.ndarray:
        return np.correlate(v, u**k, mode="same")

    s0, s1, s2, s3, s4 = (moment(w, k) for k in range(5))
    t0, t1, t2 = (moment(xw, k) for k in range(3))
    mats = np.empty((m, 3, 3))
    mats[:, 0, 0], mats[:, 0, 1], mats[:, 0, 2] = s0, s1, s2
    mats[:, 1, 0], mats[:, 1, 1], mats[:, 1, 2] = s1, s2, s3
    mats[:, 2, 0], mats[:, 2, 1], mats[:, 2, 2] = s2, s3, s4
    ridge = 1e-9 * (np.abs(s0) + 1e-12)
    for k in range(3):
        mats[:, k, k] += ridge
    rhs = np.stack([t0, t1, t2], axis=1)[:, :, None]
    fit = np.linalg.solve(mats, rhs)[:, 0, 0]

    left = np.correlate(w, (u < 0).astype(float), mode="same")
    right = np.correlate(w, (u > 0).astype(float), mode="same")
    need = max(2.0, 0.1 * half)
    ok = (s0 >= 3) & ((w > 0.5) | ((left >= need) & (right >= need)))
    if not ok.any():
        return np.full(m, np.average(x, weights=w) if w.sum() > 0 else float(np.mean(x)))
    if not ok.all():
        idx = np.arange(m)
        fit = np.interp(idx, idx[ok], fit[ok])
    return fit


def smooth_baseline(
    x: np.ndarray,
    fs: float,
    window_s: float,
    weights: np.ndarray | None = None,
    max_points: int = 201,
) -> np.ndarray:
    """Local quadratic trend of one or more channels (last axis is time).

    Unlike a rolling median this follows curved drift without bias, but it is not robust:
    any event in the window pulls it. Give ``weights`` of zero to samples that should not
    count (same shape as ``x``); :func:`robust_baseline` does that for detected excursions.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim > 1:
        flat = x.reshape(-1, x.shape[-1])
        wflat = None if weights is None else np.asarray(weights, float).reshape(flat.shape)
        rows = [
            smooth_baseline(r, fs, window_s, None if wflat is None else wflat[i], max_points)
            for i, r in enumerate(flat)
        ]
        return np.stack(rows).reshape(x.shape)
    n = len(x)
    win = int(round(window_s * fs))
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if n < 8 or win < 5:
        return x.copy()
    step = max(1, int(np.ceil(win / max_points)))
    if step > 1:
        n_blocks = int(np.ceil(n / step))
        pad = n_blocks * step - n
        xp = np.concatenate([x * w, np.zeros(pad)]).reshape(n_blocks, step)
        wp = np.concatenate([w, np.zeros(pad)]).reshape(n_blocks, step)
        wsum = wp.sum(axis=1)
        coarse = np.divide(xp.sum(axis=1), wsum, out=np.zeros(n_blocks), where=wsum > 0)
        wc = wsum / step
    else:
        coarse, wc = x, w
    fit = _local_quadratic(coarse, wc, max(2, int(round(win / step)) // 2))
    if step == 1:
        return fit
    return _upsample(fit, step, n)


def _upsample(coarse: np.ndarray, step: int, n: int) -> np.ndarray:
    """Interpolate block values back to ``n`` samples, extrapolating linearly at the ends."""
    centres = (np.arange(len(coarse)) + 0.5) * step - 0.5
    grid = np.arange(n, dtype=float)
    out = np.interp(grid, centres, coarse)
    if len(coarse) > 1:
        head = grid < centres[0]
        out[head] = coarse[0] + (grid[head] - centres[0]) * (coarse[1] - coarse[0]) / step
        tail = grid > centres[-1]
        out[tail] = coarse[-1] + (grid[tail] - centres[-1]) * (coarse[-1] - coarse[-2]) / step
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and stop (exclusive) indices of each run of True."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=False))


def excursion_mask(
    y: np.ndarray, fs: float, sigma: float, k: float = 3.0, pad_s: float = 0.5
) -> np.ndarray:
    """Samples that belong to excursions of a baseline-corrected signal.

    A run beyond ``k`` sigma is grown outwards until the signal is back within one sigma,
    so that the slow tail of an event is covered too, and then padded by ``pad_s``.
    """
    y = np.asarray(y, dtype=float)
    mask = np.zeros(len(y), dtype=bool)
    pad = int(round(pad_s * fs))
    mag = np.abs(y)
    for a, b in _runs(mag > k * sigma):
        while a > 0 and mag[a - 1] > sigma:
            a -= 1
        while b < len(y) and mag[b] > sigma:
            b += 1
        mask[max(a - pad, 0) : b + pad] = True
    return mask


def robust_baseline(
    x: np.ndarray,
    fs: float,
    window_s: float = 30.0,
    n_iter: int = 5,
    k: float = 4.0,
    pad_s: float = 0.5,
    start: str = "smooth",
) -> tuple[np.ndarray, np.ndarray]:
    """Drift estimate for one channel that neither follows events nor lags curved drift.

    A local quadratic trend (:func:`smooth_baseline`) tracks curved drift without bias but
    is pulled by events; a rolling median ignores events but is biased wherever the drift
    bends, and that bias is easily mistaken for a small event in a quiet recording. This
    combines the two virtues by iteration: fit, mark excursions beyond ``k`` robust sigmas
    of the residual, fit the trend again with those samples left out, and repeat.

    ``start`` chooses the first fit. ``"smooth"`` (the trend itself) is right for long
    records with sparse events, which is what the detector sees. ``"median"`` is right for a
    short window dominated by one event, as in velocity measurements, where the trend would
    be pulled too far to recover.

    Returns ``(baseline, quiet)`` where ``quiet`` marks samples not flagged as part of an
    excursion; estimate noise from those.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("robust_baseline takes one channel")
    n = len(x)
    if start == "median":
        base = rolling_median(x, fs, window_s)
    elif start == "smooth":
        base = smooth_baseline(x, fs, window_s)
    else:
        raise ValueError("start must be 'smooth' or 'median'")
    quiet = np.ones(n, dtype=bool)
    for _ in range(n_iter):
        resid = x - base
        sigma = float(robust_sigma(resid[quiet]))
        if not np.isfinite(sigma) or sigma <= 0:
            break
        kk = k
        busy = excursion_mask(resid, fs, sigma, k=kk, pad_s=pad_s)
        while start == "median" and busy.sum() >= 0.7 * n and kk < 64 * k:
            kk *= 2.0  # almost everything looks like an event: keep only the clearest
            busy = excursion_mask(resid, fs, sigma, k=kk, pad_s=pad_s)
        if busy.sum() >= 0.7 * n:
            break
        base = smooth_baseline(x, fs, window_s, weights=(~busy).astype(float))
        if np.array_equal(~busy, quiet):
            break
        quiet = ~busy
    return base, quiet


def baseline(
    x: np.ndarray, fs: float, method: str = "robust", window_s: float = 30.0
) -> np.ndarray:
    """Estimate slow drift along the last axis.

    ``method``:

    - ``"robust"``: iterated local quadratic trend with events bridged, see
      :func:`robust_baseline`. The default. Follows drift slower than about ``window_s``
      and keeps events shorter than about a third of it.
    - ``"median"``: rolling median over ``window_s``. Keeps events shorter than about half
      the window intact, but is biased where the drift curves.
    - ``"smooth"``: local quadratic trend, see :func:`smooth_baseline`. Not robust to events.
    - ``"linear"``: least-squares line. For short records with a steady drift.
    - ``"constant"``: the median of the whole record.
    - ``"none"``: zeros.
    """
    x = np.asarray(x, dtype=float)
    if method == "robust":
        flat = x.reshape(-1, x.shape[-1])
        return np.stack([robust_baseline(row, fs, window_s)[0] for row in flat]).reshape(x.shape)
    if method == "median":
        return rolling_median(x, fs, window_s)
    if method == "smooth":
        return smooth_baseline(x, fs, window_s)
    if method == "linear":
        t = np.arange(x.shape[-1], dtype=float)
        flat = x.reshape(-1, x.shape[-1])
        out = np.empty_like(flat)
        for i, row in enumerate(flat):
            slope, intercept = np.polyfit(t, row, 1) if len(t) > 1 else (0.0, row[0])
            out[i] = slope * t + intercept
        return out.reshape(x.shape)
    if method == "constant":
        return np.broadcast_to(np.median(x, axis=-1, keepdims=True), x.shape).copy()
    if method == "none":
        return np.zeros_like(x)
    raise ValueError(f"unknown baseline method {method!r}")
