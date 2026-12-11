"""The :class:`Recording` container used throughout phytospike."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from . import preprocess as _pp


class Marker(NamedTuple):
    """A labelled instant in a recording (a stimulus, a note, a key press)."""

    label: str
    time: float


@dataclass
class Recording:
    """A multi-channel surface-potential recording.

    Parameters
    ----------
    data:
        Array of shape ``(n_channels, n_samples)``. A 1-D array is treated as one channel.
    fs:
        Sampling rate in Hz.
    ch_names:
        One name per channel. Defaults to ``ch0, ch1, ...``.
    units:
        Physical unit of ``data``. Uncalibrated recordings should say ``"counts"`` or ``"a.u."``.
    markers:
        Stimulus or annotation markers, in seconds from the start of the recording.
    positions_mm:
        Optional electrode position along the conduction path, one value per channel.
        Needed for propagation velocity.
    meta:
        Free-form metadata (species, stimulus, source file, ...).
    """

    data: np.ndarray
    fs: float
    ch_names: list[str] = field(default_factory=list)
    units: str = "a.u."
    markers: list[Marker] = field(default_factory=list)
    positions_mm: list[float] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        data = np.asarray(self.data, dtype=float)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        if data.ndim != 2:
            raise ValueError(f"data must be 1-D or 2-D, got shape {data.shape}")
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError(f"fs must be a positive number, got {self.fs!r}")
        self.data = data
        self.fs = float(self.fs)
        if not self.ch_names:
            self.ch_names = [f"ch{i}" for i in range(data.shape[0])]
        if len(self.ch_names) != data.shape[0]:
            raise ValueError(
                f"{len(self.ch_names)} channel names for {data.shape[0]} channels"
            )
        if self.positions_mm is not None and len(self.positions_mm) != data.shape[0]:
            raise ValueError("positions_mm needs one value per channel")
        self.markers = [Marker(str(m[0]), float(m[1])) for m in self.markers]

    # ------------------------------------------------------------------ basics
    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def n_samples(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.n_samples / self.fs

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_samples) / self.fs

    def __repr__(self) -> str:
        return (
            f"<Recording {self.n_channels} ch x {self.duration:.1f} s @ {self.fs:g} Hz, "
            f"{len(self.markers)} markers, units={self.units!r}>"
        )

    def copy(self, data: np.ndarray | None = None, fs: float | None = None) -> Recording:
        return Recording(
            data=self.data.copy() if data is None else data,
            fs=self.fs if fs is None else fs,
            ch_names=list(self.ch_names),
            units=self.units,
            markers=list(self.markers),
            positions_mm=None if self.positions_mm is None else list(self.positions_mm),
            meta=dict(self.meta),
        )

    def _channel_index(self, ch: int | str) -> int:
        if isinstance(ch, str):
            if ch not in self.ch_names:
                raise KeyError(f"no channel named {ch!r}; have {self.ch_names}")
            return self.ch_names.index(ch)
        idx = int(ch)
        if not -self.n_channels <= idx < self.n_channels:
            raise IndexError(f"channel {ch} out of range for {self.n_channels} channels")
        return idx % self.n_channels

    def pick(self, channels: int | str | Sequence[int | str]) -> Recording:
        """Return a recording with only the given channels."""
        if isinstance(channels, (int, str)):
            channels = [channels]
        idx = [self._channel_index(c) for c in channels]
        return Recording(
            data=self.data[idx].copy(),
            fs=self.fs,
            ch_names=[self.ch_names[i] for i in idx],
            units=self.units,
            markers=list(self.markers),
            positions_mm=(
                None if self.positions_mm is None else [self.positions_mm[i] for i in idx]
            ),
            meta=dict(self.meta),
        )

    def crop(self, tmin: float = 0.0, tmax: float | None = None) -> Recording:
        """Keep ``tmin <= t < tmax`` and shift markers so the new start is 0 s."""
        tmax = self.duration if tmax is None else min(float(tmax), self.duration)
        tmin = max(0.0, float(tmin))
        if tmax <= tmin:
            raise ValueError(f"empty crop: tmin={tmin}, tmax={tmax}")
        i0, i1 = int(round(tmin * self.fs)), int(round(tmax * self.fs))
        out = self.copy(data=self.data[:, i0:i1].copy())
        out.markers = [
            Marker(m.label, m.time - tmin) for m in self.markers if tmin <= m.time < tmax
        ]
        return out

    def trim_edges(self, seconds: float = 0.5) -> Recording:
        """Drop the first and last ``seconds``. Recorders often click on start and stop."""
        if 2 * seconds >= self.duration:
            raise ValueError("recording is shorter than the edges to trim")
        return self.crop(seconds, self.duration - seconds)

    # ------------------------------------------------------------ processing
    def resample(self, fs_new: float) -> Recording:
        """Polyphase resampling with anti-alias filtering."""
        data = _pp.resample(self.data, self.fs, fs_new)
        return self.copy(data=data, fs=float(fs_new))

    def lowpass(self, cutoff_hz: float, order: int = 4) -> Recording:
        return self.copy(data=_pp.lowpass(self.data, self.fs, cutoff_hz, order))

    def highpass(self, cutoff_hz: float, order: int = 2) -> Recording:
        return self.copy(data=_pp.highpass(self.data, self.fs, cutoff_hz, order))

    def notch(self, freq_hz: float = 50.0, q: float = 30.0) -> Recording:
        """Remove mains hum (50 or 60 Hz)."""
        return self.copy(data=_pp.notch(self.data, self.fs, freq_hz, q))

    def detrend(self, method: str = "robust", window_s: float = 30.0) -> Recording:
        """Subtract slow electrode drift. See :func:`phytospike.preprocess.baseline`."""
        base = _pp.baseline(self.data, self.fs, method=method, window_s=window_s)
        return self.copy(data=self.data - base)

    # --------------------------------------------------------------- markers
    def marker_times(self, labels: str | Iterable[str] | None = None) -> np.ndarray:
        """Times of markers, optionally only those with the given label(s)."""
        if labels is None:
            return np.array([m.time for m in self.markers], dtype=float)
        wanted = {labels} if isinstance(labels, str) else set(labels)
        return np.array([m.time for m in self.markers if m.label in wanted], dtype=float)
