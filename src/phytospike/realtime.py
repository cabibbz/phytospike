"""Causal, sample-by-sample event detection for live recordings.

The offline detector looks at the whole file. A live system (a plant that switches a lamp,
a trap-closure trigger, a greenhouse alarm) has to decide as samples arrive. The
:class:`OnlineDetector` tracks baseline and noise with exponential averages that freeze
while an event is in progress, and reports the onset as soon as the signal has stayed above
threshold for ``min_duration_s``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from .recording import Recording

__all__ = ["OnlineEvent", "OnlineDetector", "replay", "SerialSource"]


@dataclass
class OnlineEvent:
    onset_s: float
    peak_s: float
    offset_s: float
    amplitude: float
    polarity: int

    @property
    def duration_s(self) -> float:
        return self.offset_s - self.onset_s


class OnlineDetector:
    """Streaming threshold detector with adaptive baseline and noise.

    Parameters
    ----------
    fs:
        Sampling rate of the incoming samples.
    threshold:
        Detection threshold in noise sigmas.
    release:
        The event ends when the signal has stayed within ``release`` sigmas of baseline for
        ``release_hold_s``.
    smooth_tau_s:
        Time constant of the causal smoothing filter.
    baseline_tau_s, noise_tau_s:
        Time constants of the baseline and noise trackers. The baseline tracker follows
        both level and slope, so steady drift causes no lag. Neither learns during an
        event. Use a ``baseline_tau_s`` several times longer than the rise of the events
        you want, or the tracker will follow them.
    min_duration_s:
        The signal must stay above threshold this long before an onset is declared. This is
        the detection latency, and what rejects electrode pops.
    warmup_s:
        Initial period used only to learn baseline and noise.
    max_event_s:
        Safety valve: an "event" longer than this is treated as a baseline shift, the
        trackers are reset to the current level, and no event is reported.
    on_onset, on_event:
        Callbacks. ``on_onset(time_s, polarity)`` fires at detection, ``on_event(event)``
        when the event has ended.
    """

    def __init__(
        self,
        fs: float,
        threshold: float = 5.0,
        release: float = 2.0,
        smooth_tau_s: float = 0.05,
        baseline_tau_s: float = 20.0,
        noise_tau_s: float = 20.0,
        min_duration_s: float = 0.1,
        release_hold_s: float = 0.5,
        warmup_s: float = 5.0,
        max_event_s: float = 600.0,
        on_onset: Callable[[float, int], None] | None = None,
        on_event: Callable[[OnlineEvent], None] | None = None,
    ) -> None:
        if fs <= 0 or threshold <= 0:
            raise ValueError("fs and threshold must be positive")
        self.fs = float(fs)
        self.threshold, self.release = float(threshold), float(release)
        self._a_smooth = 1.0 - np.exp(-1.0 / (smooth_tau_s * fs)) if smooth_tau_s > 0 else 1.0
        theta = float(np.exp(-1.0 / (baseline_tau_s * fs)))
        # Critically damped level-and-trend tracker (an alpha-beta filter). A plain
        # exponential average lags a drifting electrode by slope times time constant, which
        # is easily many noise sigmas; tracking the slope removes that lag.
        self._alpha, self._beta, self._theta = 1.0 - theta**2, (1.0 - theta) ** 2, theta
        self._a_noise = 1.0 - np.exp(-1.0 / (noise_tau_s * fs))
        self._min_n = max(1, int(round(min_duration_s * fs)))
        self._hold_n = max(1, int(round(release_hold_s * fs)))
        self._warm_n = max(2, int(round(warmup_s * fs)))
        self._max_n = int(round(max_event_s * fs))
        self.on_onset, self.on_event = on_onset, on_event
        self.reset()

    def reset(self) -> None:
        self._i = 0
        self._smooth: float | None = None
        self._base = 0.0
        self._trend = 0.0
        self._mad = 0.0  # running mean absolute deviation; sigma = 1.2533 * mean |x|
        self._above = 0
        self._below = 0
        self._sign = 0
        self._in_event = False
        self._cand_start = 0
        self._onset_i = 0
        self._peak_i = 0
        self._peak = 0.0

    @property
    def sigma(self) -> float:
        """Current noise estimate, of the smoothed signal the detector thresholds."""
        return 1.2533 * self._mad

    @property
    def baseline(self) -> float:
        return self._base

    def process(self, samples) -> list[OnlineEvent]:
        """Feed one sample or a chunk; return the events that ended inside it."""
        finished: list[OnlineEvent] = []
        for x in np.atleast_1d(np.asarray(samples, dtype=float)):
            ev = self._step(float(x))
            if ev is not None:
                finished.append(ev)
        return finished

    def _step(self, x: float) -> OnlineEvent | None:
        i = self._i
        self._i += 1
        if not np.isfinite(x):
            return None
        self._smooth = x if self._smooth is None else self._smooth + self._a_smooth * (
            x - self._smooth
        )
        s = self._smooth
        if i < self._warm_n:
            # Learn quickly at first: plain running averages over the warm-up.
            k = i + 1
            self._base += (s - self._base) / k
            self._mad += (abs(s - self._base) - self._mad) / k
            return None
        predicted = self._base + self._trend
        y = s - predicted
        sigma = max(self.sigma, 1e-12)
        ratio = y / sigma

        if not self._in_event:
            sign = 1 if ratio > 0 else -1
            if abs(ratio) > self.threshold and (self._above == 0 or sign == self._sign):
                if self._above == 0:
                    self._cand_start, self._sign = i, sign
                    self._peak, self._peak_i = y, i
                self._above += 1
                if abs(y) > abs(self._peak):
                    self._peak, self._peak_i = y, i
                self._coast()
                if self._above >= self._min_n:
                    self._in_event, self._below = True, 0
                    self._onset_i = self._cand_start
                    if self.on_onset is not None:
                        self.on_onset(self._onset_i / self.fs, self._sign)
            else:
                self._above = 0
                self._base = predicted + self._alpha * y
                self._trend += self._beta * y
                self._mad += self._a_noise * (min(abs(y), 3.0 * sigma) - self._mad)
            return None

        # Inside an event the trackers do not learn; the baseline coasts along its trend.
        self._coast()
        if abs(y) > abs(self._peak) and np.sign(y) == self._sign:
            self._peak, self._peak_i = y, i
        if i - self._onset_i > self._max_n:
            self._base, self._trend = s, 0.0  # a step, not an event: re-centre and carry on
            self._in_event, self._above = False, 0
            return None
        if abs(ratio) < self.release:
            self._below += 1
        else:
            self._below = 0
        if self._below >= self._hold_n:
            self._in_event, self._above = False, 0
            ev = OnlineEvent(
                onset_s=self._onset_i / self.fs,
                peak_s=self._peak_i / self.fs,
                offset_s=(i - self._hold_n + 1) / self.fs,
                amplitude=float(self._peak),
                polarity=int(self._sign),
            )
            if self.on_event is not None:
                self.on_event(ev)
            return ev
        return None

    def _coast(self) -> None:
        """Extrapolate the baseline along a trend that fades, so a wrong slope cannot run away."""
        self._base += self._trend
        self._trend *= self._theta


def replay(rec: Recording, channel: int | str = 0, chunk_s: float = 0.1) -> Iterator[np.ndarray]:
    """Yield a recorded channel in chunks, as a stand-in for a live source."""
    x = rec.data[rec._channel_index(channel)]
    step = max(1, int(round(chunk_s * rec.fs)))
    for start in range(0, len(x), step):
        yield x[start : start + step]


class SerialSource:
    """Read one number per line from a serial port (see ``hardware/arduino_stream``).

    Requires ``pip install phytospike[serial]``. Iterating yields floats as they arrive;
    lines that are not numbers are skipped.
    """

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0) -> None:
        try:
            import serial
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise ImportError(
                "SerialSource needs pyserial: pip install phytospike[serial]"
            ) from exc
        self._ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)

    def __iter__(self) -> Iterator[float]:  # pragma: no cover - needs hardware
        while True:
            line = self._ser.readline()
            if not line:
                continue
            try:
                yield float(line.decode("ascii", errors="ignore").strip().split(",")[0])
            except ValueError:
                continue

    def close(self) -> None:  # pragma: no cover - needs hardware
        self._ser.close()
