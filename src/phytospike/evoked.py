"""Stimulus-locked analysis: did the plant respond, how fast, and more than by chance?"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .detect import EventTable
from .recording import Recording

__all__ = ["epochs", "response_latencies", "response_rate"]


def epochs(
    rec: Recording,
    times: Iterable[float] | None = None,
    tmin: float = -5.0,
    tmax: float = 30.0,
    channel: int | str = 0,
    baseline: tuple[float, float] | None = (-5.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Cut the recording around stimulus times.

    Returns ``(t, segments)`` where ``segments`` has shape ``(n_kept, len(t))``. Stimuli
    whose window runs past either end of the recording are dropped. With ``baseline`` the
    mean of that interval (relative to the stimulus) is subtracted from each segment.
    """
    times = rec.marker_times() if times is None else np.asarray(list(times), dtype=float)
    x = rec.data[rec._channel_index(channel)]
    i0, i1 = int(round(tmin * rec.fs)), int(round(tmax * rec.fs))
    if i1 <= i0:
        raise ValueError("tmax must exceed tmin")
    t = np.arange(i0, i1) / rec.fs
    segs = []
    for tt in times:
        c = int(round(tt * rec.fs))
        if c + i0 < 0 or c + i1 > len(x):
            continue
        seg = x[c + i0 : c + i1].astype(float)
        if baseline is not None:
            sel = (t >= baseline[0]) & (t < baseline[1])
            if sel.any():
                seg = seg - seg[sel].mean()
        segs.append(seg)
    return t, (np.stack(segs) if segs else np.empty((0, len(t))))


def response_latencies(
    events: EventTable,
    stimulus_times: Iterable[float],
    window: tuple[float, float] = (0.0, 10.0),
    channel: int | None = None,
) -> np.ndarray:
    """Latency from each stimulus to the first event onset inside ``window``.

    One value per stimulus; ``nan`` where no event followed.
    """
    stim = np.asarray(list(stimulus_times), dtype=float)
    onsets = np.array(
        [e.onset_s for e in events if channel is None or e.channel == channel], dtype=float
    )
    onsets.sort()
    out = np.full(len(stim), np.nan)
    for i, s in enumerate(stim):
        k = np.searchsorted(onsets, s + window[0], side="left")
        if k < len(onsets) and onsets[k] <= s + window[1]:
            out[i] = onsets[k] - s
    return out


def response_rate(
    events: EventTable,
    stimulus_times: Iterable[float],
    duration_s: float,
    window: tuple[float, float] = (0.0, 10.0),
    channel: int | None = None,
) -> dict:
    """Fraction of stimuli followed by an event, against what chance would give.

    The chance level assumes events unrelated to the stimuli arrive as a Poisson process at
    the rate observed outside the response windows. ``p_value`` is the binomial probability
    of at least the observed number of responses under that null hypothesis.

    Returns ``n_stimuli``, ``n_responses``, ``rate``, ``chance_rate``, ``p_value`` and
    ``median_latency_s``.
    """
    stim = np.asarray(list(stimulus_times), dtype=float)
    lat = response_latencies(events, stim, window, channel)
    n, k = len(stim), int(np.sum(np.isfinite(lat)))
    onsets = np.array(
        [e.onset_s for e in events if channel is None or e.channel == channel], dtype=float
    )
    width = window[1] - window[0]
    in_window = np.zeros(len(onsets), dtype=bool)
    for s in stim:
        in_window |= (onsets >= s + window[0]) & (onsets <= s + window[1])
    outside_time = max(duration_s - n * width, 0.0)
    if outside_time > 0:
        background = float(np.sum(~in_window)) / outside_time
        chance = 1.0 - float(np.exp(-background * width))
    else:
        chance = float("nan")
    p_value = float("nan")
    if n and np.isfinite(chance):
        from scipy import stats

        p_value = float(stats.binom.sf(k - 1, n, chance)) if k > 0 else 1.0
    return {
        "n_stimuli": n,
        "n_responses": k,
        "rate": k / n if n else float("nan"),
        "chance_rate": chance,
        "p_value": p_value,
        "median_latency_s": float(np.nanmedian(lat)) if k else float("nan"),
    }
