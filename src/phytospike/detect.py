"""Detection and description of electrical events in plant recordings.

The detector is deliberately simple and auditable: smooth, subtract a robust baseline,
estimate noise robustly, and find excursions that exceed a multiple of the noise. Every
event is then measured (onset, peak, amplitude, duration, rise time, half width, area) so
that the numbers reported in plant electrophysiology papers can be reproduced from raw data.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, fields

import numpy as np

from . import preprocess as pp
from . import species as _species
from .recording import Recording

__all__ = ["Event", "EventTable", "detect_events", "classify_events", "amplitude_stereotypy"]


@dataclass
class Event:
    """One detected excursion from baseline. Times are seconds from the recording start."""

    channel: int
    onset_s: float
    peak_s: float
    offset_s: float
    amplitude: float  # signed, baseline to the larger phase
    peak_to_peak: float
    duration_s: float
    rise_time_s: float  # 10 % to 90 % of amplitude on the leading flank
    half_width_s: float  # full width at half maximum of the larger phase
    area: float  # integral of |signal - baseline| over the event, units x seconds
    max_slope: float  # steepest slope of the leading flank, units per second
    snr: float  # |amplitude| / noise sigma
    polarity: int  # +1 or -1, sign of the larger phase
    biphasic: bool = False
    label: str = "unclassified"

    def to_dict(self) -> dict:
        return asdict(self)


class EventTable(Sequence):
    """An ordered collection of :class:`Event` with column access and exports."""

    columns = tuple(f.name for f in fields(Event))

    def __init__(self, events: Sequence[Event] = (), noise_sigma: Sequence[float] = ()) -> None:
        self._events = sorted(events, key=lambda e: (e.onset_s, e.channel))
        self.noise_sigma = list(noise_sigma)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return EventTable(self._events[item], self.noise_sigma)
        if isinstance(item, str):
            return self.column(item)
        return self._events[item]

    def __repr__(self) -> str:
        return f"<EventTable {len(self)} events>"

    def column(self, name: str) -> np.ndarray:
        """All values of one field as an array, e.g. ``events.column("amplitude")``."""
        if name not in self.columns:
            raise KeyError(f"unknown column {name!r}; have {self.columns}")
        return np.array([getattr(e, name) for e in self._events])

    def where(self, **conditions) -> EventTable:
        """Filter by equality on fields, e.g. ``events.where(channel=0, label="ap_like")``."""
        keep = [
            e for e in self._events if all(getattr(e, k) == v for k, v in conditions.items())
        ]
        return EventTable(keep, self.noise_sigma)

    def to_dicts(self) -> list[dict]:
        return [e.to_dict() for e in self._events]

    def to_dataframe(self):
        """Return a pandas DataFrame (requires pandas)."""
        import pandas as pd

        return pd.DataFrame(self.to_dicts(), columns=list(self.columns))

    def to_csv(self, path) -> None:
        import csv

        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.columns))
            writer.writeheader()
            writer.writerows(self.to_dicts())

    def summary(self) -> str:
        if not self._events:
            return "no events"
        header = (
            f"{'ch':>2} {'onset_s':>9} {'peak_s':>9} {'dur_s':>7} {'amp':>10} {'snr':>6}  label"
        )
        rows = [
            f"{e.channel:>2} {e.onset_s:>9.2f} {e.peak_s:>9.2f} {e.duration_s:>7.2f} "
            f"{e.amplitude:>10.4g} {e.snr:>6.1f}  {e.label}{' (biphasic)' if e.biphasic else ''}"
            for e in self._events
        ]
        return "\n".join([header, *rows])


def _crossing(y: np.ndarray, i: int, j: int, level: float) -> float:
    """Fractional index where y crosses ``level`` between samples i and j (adjacent)."""
    a, b = y[i], y[j]
    if a == b:
        return float(i)
    return i + (level - a) / (b - a) * (j - i)


def _measure(y: np.ndarray, fs: float, start: int, stop: int, sigma: float, onset_frac: float):
    """Measure a single-polarity excursion spanning the supra-threshold run [start, stop)."""
    seg = y[start:stop]
    sign = 1.0 if seg[np.argmax(np.abs(seg))] >= 0 else -1.0
    z = sign * y
    n = len(z)
    peak = start + int(np.argmax(z[start:stop]))
    amp = z[peak]
    level = onset_frac * amp

    i = peak
    while i > 0 and z[i - 1] > level:
        i -= 1
    onset = _crossing(z, i - 1, i, level) if i > 0 else 0.0
    j = peak
    while j < n - 1 and z[j + 1] > level:
        j += 1
    offset = _crossing(z, j, j + 1, level) if j < n - 1 else float(n - 1)

    def flank_time(frac: float) -> float:
        k = peak
        lvl = frac * amp
        while k > 0 and z[k - 1] > lvl:
            k -= 1
        return _crossing(z, k - 1, k, lvl) if k > 0 else 0.0

    t10, t50, t90 = flank_time(0.1), flank_time(0.5), flank_time(0.9)
    k = peak
    while k < n - 1 and z[k + 1] > 0.5 * amp:
        k += 1
    t50_down = _crossing(z, k, k + 1, 0.5 * amp) if k < n - 1 else float(n - 1)

    lo, hi = int(np.floor(onset)), int(np.ceil(offset)) + 1
    area = float(np.sum(np.clip(z[lo:hi], 0, None)) / fs)
    flank = z[max(lo, 0) : peak + 1]
    slope = float(np.max(np.diff(flank)) * fs) if len(flank) > 1 else 0.0
    return {
        "sign": sign,
        "peak": peak,
        "amp": float(amp),
        "onset": onset,
        "offset": offset,
        "rise": (t90 - t10) / fs,
        "half_width": (t50_down - t50) / fs,
        "area": area,
        "slope": slope,
        "snr": float(amp / sigma) if sigma > 0 else float("inf"),
    }


def _detect_channel(
    x: np.ndarray,
    fs: float,
    ch: int,
    *,
    threshold: float,
    smooth_hz: float | None,
    baseline_method: str,
    baseline_window_s: float,
    min_duration_s: float,
    max_duration_s: float | None,
    merge_gap_s: float,
    polarity: str,
    onset_frac: float,
    merge_biphasic: bool,
    noise_sigma: float | None,
    noise_interval: tuple[float, float] | None,
    mask_k: float = 0.8,
    minor_phase: float = 0.2,
) -> tuple[list[Event], float]:
    y0 = x.astype(float)
    if smooth_hz is not None and smooth_hz < fs / 2.5:
        y0 = pp.gaussian_lowpass(y0, fs, smooth_hz)
    if baseline_method == "robust":
        base, quiet = pp.robust_baseline(
            y0, fs, baseline_window_s, k=mask_k * threshold, pad_s=max(merge_gap_s, 0.5)
        )
        y = y0 - base
    else:
        y = y0 - pp.baseline(y0, fs, method=baseline_method, window_s=baseline_window_s)
        quiet = np.ones(len(y), dtype=bool)

    if noise_sigma is not None:
        sigma = float(noise_sigma)
    elif noise_interval is not None:
        i0, i1 = (int(round(t * fs)) for t in noise_interval)
        sigma = float(pp.robust_sigma(y[max(i0, 0) : i1]))
    else:
        sigma = float(pp.robust_sigma(y[quiet]))
    if not np.isfinite(sigma) or sigma <= 0:
        return [], 0.0

    thr = threshold * sigma
    if polarity == "positive":
        mask = y > thr
    elif polarity == "negative":
        mask = y < -thr
    elif polarity == "both":
        mask = np.abs(y) > thr
    else:
        raise ValueError("polarity must be 'positive', 'negative' or 'both'")

    # Split runs at sign changes, then merge same-sign runs separated by short gaps.
    runs: list[tuple[int, int, float]] = []
    for a, b in pp._runs(mask):
        signs = np.sign(y[a:b])
        cuts = np.flatnonzero(np.diff(signs) != 0) + 1
        bounds = [0, *cuts.tolist(), b - a]
        for u, v in zip(bounds[:-1], bounds[1:], strict=False):
            runs.append((a + u, a + v, float(signs[u])))
    gap = int(round(merge_gap_s * fs))
    merged: list[tuple[int, int, float]] = []
    for run in runs:
        if merged and run[2] == merged[-1][2] and run[0] - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], run[1], run[2])
        else:
            merged.append(run)

    phases = []
    for a, b, _ in merged:
        m = _measure(y, fs, a, b, sigma, onset_frac)
        if phases and m["sign"] == phases[-1]["sign"] and m["onset"] <= phases[-1]["offset"]:
            # Two supra-threshold runs of one excursion: keep the larger measurement.
            if m["amp"] > phases[-1]["amp"]:
                m["onset"] = min(m["onset"], phases[-1]["onset"])
                m["area"] = max(m["area"], phases[-1]["area"])
                phases[-1] = m
            else:
                phases[-1]["offset"] = max(phases[-1]["offset"], m["offset"])
            continue
        phases.append(m)

    groups: list[list[dict]] = []
    for m in phases:
        prev = groups[-1] if groups else None
        if (
            merge_biphasic
            and prev is not None
            and len(prev) == 1
            and prev[0]["sign"] != m["sign"]
            and (m["onset"] - prev[0]["offset"]) / fs <= merge_gap_s
        ):
            small, big = sorted((prev[0], m), key=lambda q: q["amp"])
            if small["amp"] >= minor_phase * big["amp"]:
                prev.append(m)
            else:
                # An undershoot or a foot far smaller than the main phase is part of that
                # event, not a second phase: keep the measurements of the main phase only.
                groups[-1] = [big]
        else:
            groups.append([m])

    events: list[Event] = []
    for group in groups:
        main = max(group, key=lambda m: m["amp"])
        onset = min(m["onset"] for m in group) / fs
        offset = max(m["offset"] for m in group) / fs
        duration = offset - onset
        if duration < min_duration_s:
            continue
        if max_duration_s is not None and duration > max_duration_s:
            continue
        events.append(
            Event(
                channel=ch,
                onset_s=onset,
                peak_s=main["peak"] / fs,
                offset_s=offset,
                amplitude=main["sign"] * main["amp"],
                peak_to_peak=float(sum(m["amp"] for m in group)),
                duration_s=duration,
                rise_time_s=group[0]["rise"],
                half_width_s=main["half_width"],
                area=float(sum(m["area"] for m in group)),
                max_slope=group[0]["sign"] * group[0]["slope"],
                snr=main["snr"],
                polarity=int(main["sign"]),
                biphasic=len(group) > 1,
            )
        )
    return events, sigma


def detect_events(
    rec: Recording | np.ndarray,
    fs: float | None = None,
    *,
    species: str | None = None,
    threshold: float = 5.0,
    smooth_hz: float | None | str = "auto",
    baseline: str = "robust",
    baseline_window_s: float | None = None,
    min_duration_s: float = 0.1,
    min_amplitude: float = 0.0,
    max_duration_s: float | None = None,
    merge_gap_s: float = 0.5,
    polarity: str = "both",
    onset_frac: float = 0.1,
    merge_biphasic: bool = True,
    noise_sigma: float | Sequence[float] | None = None,
    noise_interval: tuple[float, float] | None = None,
    _mask_k: float = 0.8,
    channels: Sequence[int | str] | None = None,
) -> EventTable:
    """Find and measure excursions from baseline in every channel.

    Parameters
    ----------
    rec:
        A :class:`Recording`, or an array together with ``fs``.
    species:
        Name of a profile in :mod:`phytospike.species` (``"dionaea"``, ``"mimosa"``,
        ``"generic"``). Sets ``baseline_window_s`` and ``smooth_hz`` to values that suit the
        species' time scale, unless you pass them yourself.
    threshold:
        Detection threshold in units of the noise sigma.
    smooth_hz:
        Low-pass cutoff applied before detection (default 10 Hz, or the species' value).
        ``None`` disables smoothing. Lower it for slow waves.
    min_amplitude:
        Absolute amplitude floor in the recording's units. Use it when anything smaller
        than a known size is of no interest, however clean the recording.
    baseline, baseline_window_s:
        Drift model, see :func:`phytospike.preprocess.baseline`. The default follows drift
        slower than about ``baseline_window_s`` and keeps events shorter than about a third
        of it, so set the window to several times the longest event you expect: 10 s for a
        Venus flytrap, 30 s for Mimosa, minutes for crops and for variation potentials.
    min_duration_s, max_duration_s:
        Events outside this range of total duration are dropped.
    merge_gap_s:
        Same-polarity excursions closer than this are one event, and opposite-polarity
        neighbours closer than this are merged into one biphasic event (when the smaller
        phase is at least a fifth of the larger; a smaller one is treated as an undershoot
        of the main phase and not reported).
    polarity:
        ``"both"``, ``"positive"`` or ``"negative"``.
    onset_frac:
        Onset and offset are where the signal crosses this fraction of the peak amplitude.
    noise_sigma:
        Use a known noise level instead of estimating it (one value, or one per channel).
    noise_interval:
        ``(t0, t1)`` in seconds of event-free signal to estimate noise from. By default the
        noise is the MAD-based sigma of the baseline-corrected samples outside excursions.

    Returns
    -------
    EventTable
        Events sorted by onset. ``table.noise_sigma`` holds the per-channel noise estimate.
    """
    if not isinstance(rec, Recording):
        if fs is None:
            raise ValueError("fs is required when passing an array")
        rec = Recording(np.asarray(rec, dtype=float), fs)
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    profile = None if species is None else _species.get(species)
    if baseline_window_s is None:
        baseline_window_s = 30.0 if profile is None else profile.detect_window_s
    if isinstance(smooth_hz, str):
        if smooth_hz != "auto":
            raise ValueError("smooth_hz must be a number, None or 'auto'")
        smooth_hz = 10.0 if profile is None else profile.detect_smooth_hz
    idx = range(rec.n_channels) if channels is None else [rec._channel_index(c) for c in channels]
    sigmas_in = None
    if noise_sigma is not None:
        sigmas_in = np.broadcast_to(np.asarray(noise_sigma, dtype=float), (rec.n_channels,))

    events: list[Event] = []
    sigmas = [float("nan")] * rec.n_channels
    for ch in idx:
        found, sigma = _detect_channel(
            rec.data[ch],
            rec.fs,
            ch,
            threshold=threshold,
            smooth_hz=smooth_hz,
            baseline_method=baseline,
            baseline_window_s=baseline_window_s,
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
            merge_gap_s=merge_gap_s,
            polarity=polarity,
            onset_frac=onset_frac,
            merge_biphasic=merge_biphasic,
            noise_sigma=None if sigmas_in is None else float(sigmas_in[ch]),
            noise_interval=noise_interval,
            mask_k=_mask_k,
        )
        events.extend(e for e in found if abs(e.amplitude) >= min_amplitude)
        sigmas[ch] = sigma
    return EventTable(events, sigmas)


def classify_events(
    events: EventTable,
    *,
    species: str | None = None,
    artifact_max_half_width_s: float = 0.1,
    ap_half_width_s: tuple[float, float] | None = None,
    slow_wave_min_half_width_s: float = 30.0,
) -> EventTable:
    """Label events by time scale: ``artifact``, ``ap_like``, ``slow_wave``, ``unclassified``.

    This is a triage by duration only, and the defaults are generic. Electrode pops and
    motion steps are much faster than any plant potential; action potentials last from
    under a second (Venus flytrap) to tens of seconds (most crops); wound-induced variation
    potentials and system potentials last minutes. ``species="dionaea"`` (or another profile
    name) uses that species' range of action potential half-widths instead of the generic
    0.2 to 30 s.

    Duration alone cannot prove that an event is an action potential. The physiological
    criteria are an all-or-none amplitude (see :func:`amplitude_stereotypy`) and propagation
    without decrement (see :func:`phytospike.propagation_velocity`).
    """
    if ap_half_width_s is None:
        ap_half_width_s = (0.2, 30.0) if species is None else _species.get(species).ap_half_width_s
    lo, hi = ap_half_width_s
    for e in events:
        w = e.half_width_s
        if w < artifact_max_half_width_s:
            e.label = "artifact"
        elif w >= slow_wave_min_half_width_s:
            e.label = "slow_wave"
        elif lo <= w <= hi:
            e.label = "ap_like"
        else:
            e.label = "unclassified"
    return events


def amplitude_stereotypy(events: EventTable) -> float:
    """Coefficient of variation of event amplitudes (robust: MAD-based sigma over median).

    Action potentials are all-or-none, so a train of them has a low value (well under 0.3 in
    clean recordings). Graded responses such as variation potentials scale with stimulus
    strength and distance and give larger values. Returns ``nan`` for fewer than 3 events.
    """
    amps = np.abs(events.column("amplitude")) if len(events) else np.array([])
    if len(amps) < 3:
        return float("nan")
    med = float(np.median(amps))
    return float(pp.robust_sigma(amps) / med) if med > 0 else float("nan")
