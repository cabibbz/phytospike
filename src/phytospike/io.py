"""Readers and writers.

Supported today:

- WAV files, including those written by Backyard Brains SpikeRecorder (Plant SpikerBox),
  together with the ``-events.txt`` marker file SpikeRecorder saves next to them.
- Delimited text (CSV/TSV), the usual output of Arduino and data-logger sketches.
"""

from __future__ import annotations

import csv
import os
import wave
from pathlib import Path

import numpy as np

from .recording import Marker, Recording

__all__ = ["read", "read_wav", "read_byb", "read_csv", "write_csv", "write_wav"]


def _read_pcm(path: str | os.PathLike) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as fh:
        fs = fh.getframerate()
        n_ch = fh.getnchannels()
        width = fh.getsampwidth()
        raw = fh.readframes(fh.getnframes())
    if width == 1:  # 8-bit WAV is unsigned
        x = np.frombuffer(raw, dtype=np.uint8).astype(float) - 128.0
    elif width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(float)
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(float)
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(float)
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    n_frames = len(x) // n_ch
    return x[: n_frames * n_ch].reshape(n_frames, n_ch).T.copy(), float(fs)


def read_wav(path: str | os.PathLike, scale: float = 1.0, units: str = "counts") -> Recording:
    """Read a PCM or float WAV file.

    Integer samples are returned as raw ADC counts multiplied by ``scale``. Pass the volts-per
    -count of your amplifier and ``units="mV"`` if you know the calibration; consumer plant
    amplifiers usually do not document one, in which case amplitudes are relative.
    """
    try:
        data, fs = _read_pcm(path)
    except wave.Error:
        from scipy.io import wavfile  # float WAVs are not handled by the stdlib reader

        fs, arr = wavfile.read(str(path))
        arr = np.asarray(arr, dtype=float)
        data = arr[np.newaxis, :] if arr.ndim == 1 else arr.T.copy()
    return Recording(
        data=data * scale, fs=fs, units=units, meta={"source": str(path), "format": "wav"}
    )


def _parse_byb_events(path: Path) -> tuple[list[Marker], dict]:
    markers: list[Marker] = []
    settings: dict = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip().lstrip("﻿")
            if not line or line.startswith("#") or "," not in line:
                continue
            label, _, value = line.partition(",")
            label = label.strip()
            try:
                t = float(value.strip())
            except ValueError:
                continue
            if label.startswith("_"):  # SpikeRecorder stores threshold settings this way
                settings[label] = t
            else:
                markers.append(Marker(label, t))
    markers.sort(key=lambda m: m.time)
    return markers, settings


def read_byb(path: str | os.PathLike, scale: float = 1.0, units: str = "counts") -> Recording:
    """Read a Backyard Brains SpikeRecorder recording and its event markers.

    SpikeRecorder saves ``NAME.wav`` and, when keys were pressed during the recording,
    ``NAME-events.txt`` with one ``marker id, time in seconds`` pair per line.
    """
    path = Path(path)
    rec = read_wav(path, scale=scale, units=units)
    rec.meta["format"] = "byb"
    events_path = path.with_name(path.stem + "-events.txt")
    if events_path.exists():
        markers, settings = _parse_byb_events(events_path)
        rec.markers = [m for m in markers if 0 <= m.time <= rec.duration]
        if settings:
            rec.meta["spikerecorder_settings"] = settings
    return rec


def read_csv(
    path: str | os.PathLike,
    fs: float | None = None,
    time_col: str | int | None = None,
    delimiter: str | None = None,
    units: str = "a.u.",
) -> Recording:
    """Read delimited text with one sample per row and one column per channel.

    Give ``fs`` for files with no time column. With ``time_col`` (a header name or column
    index, in seconds) the sampling rate is taken from the median time step. A header row is
    detected automatically. Rows that fail to parse are skipped.
    """
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        text = fh.read()
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path} has no data rows")
    if delimiter is None:
        delimiter = max([",", "\t", ";", " "], key=lambda d: lines[0].count(d))
    rows = list(csv.reader(lines, delimiter=delimiter, skipinitialspace=True))

    def _is_number(s: str) -> bool:
        try:
            float(s)
        except ValueError:
            return False
        return True

    header: list[str] | None = None
    if not all(_is_number(c) for c in rows[0] if c.strip()):
        header = [c.strip() for c in rows[0]]
        rows = rows[1:]
    n_cols = max(len(r) for r in rows) if rows else 0
    parsed = []
    for r in rows:
        if len(r) != n_cols:
            continue
        try:
            parsed.append([float(c) for c in r])
        except ValueError:
            continue
    if not parsed:
        raise ValueError(f"{path} has no numeric rows")
    table = np.asarray(parsed, dtype=float).T
    names = header if header and len(header) == n_cols else [f"ch{i}" for i in range(n_cols)]

    t_idx: int | None = None
    if time_col is not None:
        t_idx = names.index(time_col) if isinstance(time_col, str) else int(time_col)
    elif header and fs is None:
        for i, name in enumerate(names):
            if name.lower() in {"t", "time", "time_s", "seconds", "s"}:
                t_idx = i
                break
    if t_idx is not None:
        t = table[t_idx]
        dt = float(np.median(np.diff(t)))
        if not dt > 0:
            raise ValueError("time column is not increasing")
        fs = 1.0 / dt if fs is None else fs
        keep = [i for i in range(n_cols) if i != t_idx]
        table = table[keep]
        names = [names[i] for i in keep]
    if fs is None:
        raise ValueError("give fs=... or a time column")
    return Recording(
        data=table, fs=fs, ch_names=list(names), units=units,
        meta={"source": str(path), "format": "csv"},
    )


def read(path: str | os.PathLike, **kwargs) -> Recording:
    """Read a recording, choosing the reader from the file extension."""
    suffix = Path(path).suffix.lower()
    if suffix == ".wav":
        return read_byb(path, **kwargs)
    if suffix in {".csv", ".tsv", ".txt"}:
        return read_csv(path, **kwargs)
    raise ValueError(f"do not know how to read {suffix!r} files; use .wav or .csv")


def write_csv(rec: Recording, path: str | os.PathLike) -> None:
    """Write ``time_s`` plus one column per channel."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", *rec.ch_names])
        t = rec.times
        for i in range(rec.n_samples):
            writer.writerow([f"{t[i]:.6f}", *(f"{v:.6g}" for v in rec.data[:, i])])


def write_wav(rec: Recording, path: str | os.PathLike, peak: float | None = None) -> float:
    """Write 16-bit PCM. Returns the scale used, so ``value = count * scale``.

    Also writes a SpikeRecorder-style ``-events.txt`` file when the recording has markers.
    """
    peak = float(np.max(np.abs(rec.data))) if peak is None else float(peak)
    scale = peak / 32767.0 if peak > 0 else 1.0
    counts = np.clip(np.round(rec.data / scale), -32768, 32767).astype("<i2")
    path = Path(path)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(rec.n_channels)
        fh.setsampwidth(2)
        fh.setframerate(int(round(rec.fs)))
        fh.writeframes(counts.T.tobytes())
    if rec.markers:
        with open(path.with_name(path.stem + "-events.txt"), "w", encoding="utf-8") as fh:
            fh.write("# Marker IDs can be arbitrary strings.\n# Marker ID,\tTime (in s)\n")
            for m in rec.markers:
                fh.write(f"{m.label},\t{m.time:.4f}\n")
    return scale
