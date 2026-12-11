"""Synthetic recordings with known ground truth.

Real plant recordings have no labels: nobody knows exactly when an event began or how fast
it travelled. Detection and velocity code therefore has to be checked against simulations
where the truth is known. The noise model includes what surface electrodes actually show:
1/f background, slow drift, mains hum and electrode pops.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import species as _species
from .models import ap_waveform, variation_potential
from .recording import Marker, Recording

__all__ = ["colored_noise", "simulate_recording"]


def colored_noise(n: int, beta: float = 1.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Unit-variance Gaussian noise with a power spectrum proportional to ``1 / f**beta``."""
    rng = np.random.default_rng() if rng is None else rng
    if n < 2:
        return np.zeros(n)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = spec / f ** (beta / 2.0)
    spec[0] = 0.0
    x = np.fft.irfft(spec, n)
    sd = x.std()
    return x / sd if sd > 0 else x


def simulate_recording(
    duration_s: float = 120.0,
    fs: float = 100.0,
    events: int | Sequence[dict] = 3,
    *,
    species: str | _species.SpeciesProfile = "generic",
    n_channels: int = 1,
    spacing_mm: float = 20.0,
    velocity_mm_s: float | None = None,
    amplitude: float = 1.0,
    noise_rms: float = 0.05,
    noise_beta: float = 1.0,
    drift_rms: float = 0.3,
    drift_cutoff_hz: float = 0.005,
    mains_hz: float | None = None,
    mains_amplitude: float = 0.0,
    pops_per_min: float = 0.0,
    seed: int | None = None,
) -> tuple[Recording, list[dict]]:
    """Simulate a surface recording and return it with its ground truth.

    Parameters
    ----------
    events:
        Either a number of action potentials to place at random (well separated) times, or
        a list of dicts. Each dict has ``time`` (stimulus time at the source, s) and
        optionally ``kind`` (``"ap"`` or ``"vp"``), ``amplitude`` and, for ``"vp"``,
        ``distance_mm`` (wound to first electrode, default 15).
    species:
        Profile giving the action potential shape and default velocity.
    n_channels, spacing_mm:
        Electrodes in a line, ``spacing_mm`` apart, the first one nearest the source.
    velocity_mm_s:
        Action potential conduction velocity. Defaults to the species' typical value.
    noise_rms, noise_beta:
        Background noise level (in units of ``amplitude``) and spectral exponent.
    drift_rms, drift_cutoff_hz:
        RMS of slow electrode drift: a random walk with nothing faster than
        ``drift_cutoff_hz``. Faster wander belongs in ``noise_beta`` (try 1.5 to 2).
    mains_hz, mains_amplitude:
        Optional mains interference. Needs ``fs`` above twice ``mains_hz``.
    pops_per_min:
        Rate of sharp electrode artefacts (one-sample steps that decay in about 20 ms).

    Returns
    -------
    (Recording, truth)
        ``truth`` has one dict per event per channel: ``channel``, ``kind``, ``onset_s``
        (arrival of the signal at that electrode), ``peak_s``, ``amplitude``.
        Stimulus times are also stored as markers labelled ``"stim"``.
    """
    rng = np.random.default_rng(seed)
    prof = _species.get(species)
    n = int(round(duration_s * fs))
    if n < 8:
        raise ValueError("duration too short")
    t = np.arange(n) / fs
    velocity = prof.typical_velocity_mm_s if velocity_mm_s is None else float(velocity_mm_s)
    positions = [i * spacing_mm for i in range(n_channels)]

    if isinstance(events, (int, np.integer)):
        span = 6.0 * prof.ap_decay_s + positions[-1] / velocity
        usable = duration_s - span - 2.0
        if events > 0 and usable <= 0:
            raise ValueError("duration too short for the requested events")
        min_gap = min(span, usable / max(events, 1))
        times = _spaced_times(int(events), 2.0, 2.0 + usable, min_gap, rng)
        events = [{"time": float(tt), "kind": "ap"} for tt in times]

    data = np.zeros((n_channels, n))
    truth: list[dict] = []
    markers: list[Marker] = []
    for ev in events:
        t0 = float(ev["time"])
        kind = ev.get("kind", "ap")
        amp = float(ev.get("amplitude", amplitude))
        markers.append(Marker("stim", t0))
        for ch, pos in enumerate(positions):
            if kind == "ap":
                arrival = t0 + pos / velocity
                wave = amp * ap_waveform(t - arrival, prof.ap_rise_s, prof.ap_decay_s)
                peak_amp = amp
                onset = arrival
            elif kind == "vp":
                dist = float(ev.get("distance_mm", 15.0)) + pos
                wave = variation_potential(t - t0, dist, amplitude=amp)
                peak_amp = float(wave.max())
                above = np.flatnonzero(wave >= 0.1 * peak_amp)
                onset = t[above[0]] if len(above) else t0
            else:
                raise ValueError(f"unknown event kind {kind!r}")
            data[ch] += wave
            truth.append(
                {
                    "channel": ch,
                    "kind": kind,
                    "onset_s": float(onset),
                    "peak_s": float(t[int(np.argmax(np.abs(wave)))]),
                    "amplitude": float(peak_amp),
                }
            )

    for ch in range(n_channels):
        if noise_rms > 0:
            data[ch] += noise_rms * colored_noise(n, noise_beta, rng)
        if drift_rms > 0:
            data[ch] += drift_rms * _slow_drift(n, fs, drift_cutoff_hz, rng)
        if mains_hz and mains_amplitude > 0:
            if mains_hz >= fs / 2:
                raise ValueError("mains_hz must be below the Nyquist frequency")
            data[ch] += mains_amplitude * np.sin(2 * np.pi * mains_hz * t + rng.uniform(0, 6.28))
        if pops_per_min > 0:
            n_pops = rng.poisson(pops_per_min * duration_s / 60.0)
            for _ in range(n_pops):
                k = int(rng.integers(0, n))
                size = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0) * amplitude
                tail = np.arange(n - k) / fs
                data[ch, k:] += size * np.exp(-tail / 0.02)

    rec = Recording(
        data=data,
        fs=fs,
        units="a.u.",
        markers=markers,
        positions_mm=positions,
        meta={"simulated": True, "species": prof.name, "velocity_mm_s": velocity, "seed": seed},
    )
    return rec, truth


def _slow_drift(n: int, fs: float, cutoff_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS random-walk drift with nothing faster than ``cutoff_hz``."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    keep = (f > 0) & (f <= max(cutoff_hz, 1.5 * fs / n))
    spec[~keep] = 0.0
    spec[keep] = spec[keep] / f[keep]
    x = np.fft.irfft(spec, n)
    rms = np.sqrt(np.mean(x**2))
    return x / rms if rms > 0 else x


def _spaced_times(k: int, lo: float, hi: float, min_gap: float, rng) -> np.ndarray:
    """``k`` sorted random times in [lo, hi] at least ``min_gap`` apart."""
    if k <= 0:
        return np.array([])
    slack = (hi - lo) - (k - 1) * min_gap
    if slack < 0:
        return np.linspace(lo, hi, k)
    offsets = np.sort(rng.uniform(0.0, slack, k))
    return lo + offsets + np.arange(k) * min_gap
