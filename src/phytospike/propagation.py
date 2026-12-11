"""Propagation of electrical signals between electrodes.

Velocity and amplitude decrement are how the field tells signal types apart: action
potentials travel at constant speed and amplitude, while variation potentials slow down and
shrink with distance from the wound.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from . import preprocess as pp
from .recording import Recording

__all__ = ["estimate_lag", "propagation_velocity"]


def _halfmax_time(y: np.ndarray, fs: float) -> tuple[float, float]:
    """Time (s) at which the largest excursion first reaches half its peak, and the peak."""
    k = int(np.argmax(np.abs(y)))
    amp = y[k]
    z = y * np.sign(amp) if amp != 0 else y
    half = 0.5 * abs(amp)
    i = k
    while i > 0 and z[i - 1] > half:
        i -= 1
    if i == 0:
        return 0.0, float(amp)
    a, b = z[i - 1], z[i]
    frac = (half - a) / (b - a) if b != a else 0.0
    return (i - 1 + frac) / fs, float(amp)


def estimate_lag(
    a: np.ndarray,
    b: np.ndarray,
    fs: float,
    *,
    method: str = "halfmax",
    max_lag_s: float | None = None,
) -> dict:
    """Delay of signal ``b`` relative to ``a`` (positive when ``b`` is later).

    ``method``:

    - ``"halfmax"``: difference between the times each channel first reaches half of its own
      peak. This is the onset latency electrophysiologists read off a trace, and it is not
      biased when the waveform broadens with distance.
    - ``"xcorr"``: lag of the peak of the normalised cross-correlation, refined to
      sub-sample precision by parabolic interpolation. Best for noisy but shape-preserving
      signals such as action potentials.

    Returns a dict with ``lag_s``, ``amplitude_a``, ``amplitude_b`` and, for ``xcorr``,
    ``correlation`` (peak normalised cross-correlation, 0 to 1).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of the same length")
    a = a - np.median(a)
    b = b - np.median(b)
    ta, amp_a = _halfmax_time(a, fs)
    tb, amp_b = _halfmax_time(b, fs)
    out = {"amplitude_a": amp_a, "amplitude_b": amp_b}
    if method == "halfmax":
        out["lag_s"] = tb - ta
        return out
    if method != "xcorr":
        raise ValueError("method must be 'halfmax' or 'xcorr'")

    n = len(a)
    xc = signal.correlate(b, a, mode="full", method="fft")
    lags = signal.correlation_lags(n, n, mode="full")
    norm = np.sqrt(np.sum(a * a) * np.sum(b * b))
    xc = xc / norm if norm > 0 else xc
    if max_lag_s is not None:
        keep = np.abs(lags) <= int(round(max_lag_s * fs))
        xc, lags = xc[keep], lags[keep]
    k = int(np.argmax(xc))
    shift = 0.0
    if 0 < k < len(xc) - 1:
        y0, y1, y2 = xc[k - 1], xc[k], xc[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            shift = 0.5 * (y0 - y2) / denom
    out["lag_s"] = float((lags[k] + shift) / fs)
    out["correlation"] = float(xc[k])
    return out


def propagation_velocity(
    rec: Recording,
    distance_mm: float | None = None,
    *,
    ch_a: int | str = 0,
    ch_b: int | str = 1,
    window: tuple[float, float] | None = None,
    method: str = "halfmax",
    smooth_hz: float | None = 10.0,
    baseline: str = "robust",
    baseline_window_s: float | None = None,
    max_lag_s: float | None = None,
) -> dict:
    """Conduction velocity between two electrodes.

    Parameters
    ----------
    rec:
        Recording with at least two channels.
    distance_mm:
        Electrode spacing along the conduction path. Defaults to the difference of
        ``rec.positions_mm`` for the two channels.
    window:
        ``(t0, t1)`` in seconds containing one event on both channels. Analyse one event at
        a time: with several events in the window the largest one is used on each channel.
    method:
        ``"halfmax"`` or ``"xcorr"``, see :func:`estimate_lag`.
    baseline, baseline_window_s:
        Drift removed from each channel before timing. By default one smooth trend is fitted
        to the whole window with the event left out.

    Returns
    -------
    dict
        ``lag_s`` (positive when ``ch_b`` is later), ``velocity_mm_s`` (always positive,
        ``inf`` for zero lag), ``direction`` (``"a->b"`` or ``"b->a"``), ``amplitude_ratio``
        (downstream over upstream amplitude; near 1 for an action potential, below 1 for a
        decrementing variation potential) and the per-channel amplitudes.
    """
    ia, ib = rec._channel_index(ch_a), rec._channel_index(ch_b)
    if ia == ib:
        raise ValueError("ch_a and ch_b must differ")
    if distance_mm is None:
        if rec.positions_mm is None:
            raise ValueError("give distance_mm or set rec.positions_mm")
        distance_mm = abs(rec.positions_mm[ib] - rec.positions_mm[ia])
    if distance_mm <= 0:
        raise ValueError("distance_mm must be positive")
    seg = rec.crop(*window) if window is not None else rec
    x = seg.data[[ia, ib]]
    if smooth_hz is not None and smooth_hz < seg.fs / 2.5:
        x = pp.gaussian_lowpass(x, seg.fs, smooth_hz)
    if baseline_window_s is None:
        baseline_window_s = seg.duration  # one trend for the whole window, event left out
    if baseline == "robust":
        base = [pp.robust_baseline(row, seg.fs, baseline_window_s, start="median")[0] for row in x]
        x = x - np.stack(base)
    else:
        x = x - pp.baseline(x, seg.fs, method=baseline, window_s=baseline_window_s)
    res = estimate_lag(x[0], x[1], seg.fs, method=method, max_lag_s=max_lag_s)
    lag = res["lag_s"]
    res["distance_mm"] = float(distance_mm)
    res["velocity_mm_s"] = float(distance_mm / abs(lag)) if lag != 0 else float("inf")
    res["direction"] = "a->b" if lag >= 0 else "b->a"
    up, down = (
        (res["amplitude_a"], res["amplitude_b"])
        if lag >= 0
        else (res["amplitude_b"], res["amplitude_a"])
    )
    res["amplitude_ratio"] = float(abs(down) / abs(up)) if up != 0 else float("nan")
    return res
