"""Mechanistic and phenomenological models of plant electrical signalling.

They serve two purposes: teaching (what makes a signal an action potential) and testing
(recordings with known onset, amplitude and velocity to check analysis code against).

- :class:`FitzHughNagumoCable`: an excitable cable. Shows threshold, all-or-none amplitude,
  refractoriness and constant-velocity propagation, calibrated to a velocity and duration.
- :func:`variation_potential`: a wound signal that decrements and slows with distance.
- :class:`TrapCounter`: the Venus flytrap's memory of recent action potentials.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["FitzHughNagumoCable", "variation_potential", "ap_waveform", "TrapCounter"]


def ap_waveform(t: np.ndarray, rise_s: float, decay_s: float) -> np.ndarray:
    """Unit-peak action potential shape: a difference of exponentials starting at ``t = 0``."""
    if not 0 < rise_s < decay_s:
        raise ValueError("need 0 < rise_s < decay_s")
    t = np.asarray(t, dtype=float)
    t_peak = np.log(decay_s / rise_s) * rise_s * decay_s / (decay_s - rise_s)
    norm = np.exp(-t_peak / decay_s) - np.exp(-t_peak / rise_s)
    tt = np.clip(t, 0.0, None)
    w = (np.exp(-tt / decay_s) - np.exp(-tt / rise_s)) / norm
    return np.where(t >= 0, w, 0.0)


def variation_potential(
    t: np.ndarray,
    distance_mm: float,
    *,
    diffusivity_mm2_s: float = 20.0,
    clearance_s: float = 120.0,
    half_saturation: float = 0.02,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Variation potential at ``distance_mm`` from a wound made at ``t = 0``.

    A wound substance spreads by (effective) diffusion along the stem and is cleared with
    time constant ``clearance_s``; the membrane depolarises as a saturating function of its
    local concentration. This reproduces the three hallmarks that separate a variation
    potential from an action potential: the amplitude shrinks with distance, the apparent
    velocity falls with distance, and the waveform broadens. It is a minimal sketch of the
    chemical hypothesis (reviewed by Vodeneev et al. 2015), not a fitted physiological model.

    Returns the depolarisation in the units of ``amplitude`` (its value at saturation).
    """
    if distance_mm <= 0:
        raise ValueError("distance_mm must be positive")
    t = np.asarray(t, dtype=float)
    tt = np.clip(t, 1e-9, None)
    conc = (
        np.exp(-(distance_mm**2) / (4.0 * diffusivity_mm2_s * tt) - tt / clearance_s)
        / np.sqrt(4.0 * np.pi * diffusivity_mm2_s * tt)
    )
    conc = np.where(t > 0, conc, 0.0)
    return amplitude * conc / (half_saturation + conc)


class FitzHughNagumoCable:
    """A one-dimensional excitable cable with FitzHugh-Nagumo kinetics.

    .. math::

        \\partial_t u = D \\partial_{xx} u + u (1 - u)(u - a) - w + I, \\qquad
        \\partial_t w = \\varepsilon (u - \\gamma w)

    The dimensionless model is rescaled so that a propagating pulse has the requested
    conduction velocity and half-width, which makes it a ground-truth generator for
    velocity estimators: the true speed of the developed pulse is known by construction.

    Parameters
    ----------
    length_mm:
        Cable length.
    velocity_mm_s, half_width_s:
        Target conduction velocity and pulse width at half maximum.
    a, eps, gamma:
        Excitability threshold, recovery rate and recovery gain of the kinetics.
    """

    def __init__(
        self,
        length_mm: float = 100.0,
        velocity_mm_s: float = 30.0,
        half_width_s: float = 2.0,
        a: float = 0.1,
        eps: float = 0.01,
        gamma: float = 2.0,
    ) -> None:
        if min(length_mm, velocity_mm_s, half_width_s) <= 0:
            raise ValueError("length, velocity and half width must be positive")
        self.length_mm = float(length_mm)
        self.velocity_mm_s = float(velocity_mm_s)
        self.half_width_s = float(half_width_s)
        self.a, self.eps, self.gamma = float(a), float(eps), float(gamma)
        self._dx, self._dt = 0.5, 0.05  # dimensionless grid; D = 1, D dt / dx^2 = 0.2
        c0, w0, self._peak = self._calibrate()
        self.time_scale_s = self.half_width_s / w0  # seconds per model time unit
        self.space_scale_mm = self.velocity_mm_s * self.time_scale_s / c0  # mm per unit
        self._stimuli: list[tuple[float, float, float, float, float]] = []

    # ------------------------------------------------------------- numerics
    def _step(self, u, w, current):
        lap = np.empty_like(u)
        lap[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
        lap[0] = 2 * (u[1] - u[0])  # no-flux ends
        lap[-1] = 2 * (u[-2] - u[-1])
        du = lap / self._dx**2 + u * (1 - u) * (u - self.a) - w + current
        dw = self.eps * (u - self.gamma * w)
        return u + self._dt * du, w + self._dt * dw

    def _calibrate(self) -> tuple[float, float, float]:
        """Speed (units per time unit), half-width (time units) and peak of the pulse."""
        n = 600
        u, w = np.zeros(n), np.zeros(n)
        probes = (300, 500)
        traces = {p: [] for p in probes}
        zero = np.zeros(n)
        kick = np.zeros(n)
        kick[:10] = 0.5
        n_steps = int(1200 / self._dt)
        for k in range(n_steps):
            u, w = self._step(u, w, kick if k * self._dt < 5.0 else zero)
            for p in probes:
                traces[p].append(u[p])
        t = np.arange(n_steps) * self._dt
        cross, width, peak = [], 0.0, 1.0
        for p in probes:
            tr = np.asarray(traces[p])
            peak = tr.max()
            if peak < 0.5:
                raise RuntimeError("kinetics are not excitable: no propagating pulse")
            above = np.flatnonzero(tr > 0.5 * peak)
            cross.append(t[above[0]])
            width = t[above[-1]] - t[above[0]]
        speed = (probes[1] - probes[0]) * self._dx / (cross[1] - cross[0])
        return float(speed), float(width), float(peak)

    # --------------------------------------------------------------- public
    def stimulate(
        self,
        time_s: float,
        position_mm: float = 0.0,
        strength: float = 0.5,
        duration_s: float | None = None,
        width_mm: float | None = None,
    ) -> FitzHughNagumoCable:
        """Schedule a current pulse. ``strength`` around 0.5 is well above threshold."""
        duration_s = 5.0 * self.time_scale_s if duration_s is None else duration_s
        width_mm = 5.0 * self.space_scale_mm if width_mm is None else width_mm
        self._stimuli.append(
            (float(time_s), float(position_mm), float(strength), float(duration_s), float(width_mm))
        )
        return self

    def clear(self) -> FitzHughNagumoCable:
        self._stimuli.clear()
        return self

    def run(
        self,
        duration_s: float,
        electrodes_mm: tuple[float, ...] | list[float] = (20.0, 60.0),
        fs: float = 100.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate and return ``(t, v)`` with ``v`` of shape ``(n_electrodes, n_samples)``.

        ``v`` is the membrane variable scaled so that rest is 0 and the peak of a fully
        developed pulse is 1. The pulse needs roughly its own length (velocity times
        duration) to develop: close to the stimulus, and near the cable ends, the apparent
        velocity is higher than the calibrated one. Place electrodes accordingly.
        """
        for pos in electrodes_mm:
            if not 0 <= pos <= self.length_mm:
                raise ValueError(f"electrode at {pos} mm is outside the cable")
        n = max(int(round(self.length_mm / self.space_scale_mm / self._dx)) + 1, 8)
        x_mm = np.arange(n) * self._dx * self.space_scale_mm
        u, w = np.zeros(n), np.zeros(n)
        n_steps = int(np.ceil(duration_s / self.time_scale_s / self._dt))
        t_model_s = np.arange(n_steps) * self._dt * self.time_scale_s
        out = np.empty((len(electrodes_mm), n_steps))
        zero = np.zeros(n)
        footprints = [
            (t0, t0 + dur, np.where(np.abs(x_mm - pos) <= max(width / 2, 1e-9), strength, 0.0))
            for t0, pos, strength, dur, width in self._stimuli
        ]
        for fp in footprints:
            if not fp[2].any():  # narrower than the grid: drive the nearest node
                idx = [s for s in self._stimuli if s[0] == fp[0]][0]
                fp[2][int(np.argmin(np.abs(x_mm - idx[1])))] = idx[2]
        for k in range(n_steps):
            now = t_model_s[k]
            current = zero
            for t0, t1, shape in footprints:
                if t0 <= now < t1:
                    current = current + shape
            u, w = self._step(u, w, current)
            for i, pos in enumerate(electrodes_mm):
                out[i, k] = np.interp(pos, x_mm, u)
        t = np.arange(int(np.floor(duration_s * fs))) / fs
        v = np.stack([np.interp(t, t_model_s, row) for row in out]) / self._peak
        return t, v


@dataclass
class TrapCounter:
    """The Venus flytrap's short-term memory, as a leaky counter of action potentials.

    One touch of a trigger hair fires one action potential and primes the trap; a second
    within about half a minute closes it; continued stimulation by struggling prey switches
    on digestion (Boehm et al. 2016, Curr Biol). The memory is carried by cytosolic calcium
    that decays between stimuli (Suda et al. 2020, Nat Plants). Here each action potential
    adds one unit to a trace that decays exponentially, and the trap snaps when the trace
    reaches a threshold set so that two action potentials ``memory_window_s`` apart are just
    enough. The parameters reproduce that behaviour; they are not fitted to calcium data.

    Parameters
    ----------
    memory_window_s:
        Longest interval between two action potentials that still closes the trap.
    decay_tau_s:
        Decay time constant of the trace.
    refractory_s:
        Minimum interval between two action potentials; touches inside it are ignored.
    digestion_count:
        Total action potentials after which digestion is switched on. Boehm et al. report
        digestive gene expression after more than three, rising with the count.
    """

    memory_window_s: float = 30.0
    decay_tau_s: float = 15.0
    refractory_s: float = 1.0
    digestion_count: int = 5
    trace: float = 0.0
    ap_count: int = 0
    closed: bool = False
    closed_at_s: float | None = None
    _last_ap_s: float | None = field(default=None, repr=False)
    _last_update_s: float = field(default=0.0, repr=False)

    @property
    def threshold(self) -> float:
        return 1.0 + float(np.exp(-self.memory_window_s / self.decay_tau_s))

    @property
    def digesting(self) -> bool:
        return self.closed and self.ap_count >= self.digestion_count

    def _decay_to(self, time_s: float) -> None:
        if time_s < self._last_update_s:
            raise ValueError("stimuli must be given in time order")
        self.trace *= float(np.exp(-(time_s - self._last_update_s) / self.decay_tau_s))
        self._last_update_s = time_s

    def touch(self, time_s: float) -> bool:
        """Touch a trigger hair at ``time_s``. Returns True if an action potential fired."""
        self._decay_to(time_s)
        if self._last_ap_s is not None and time_s - self._last_ap_s < self.refractory_s:
            return False
        self._last_ap_s = time_s
        self.ap_count += 1
        self.trace += 1.0
        if not self.closed and self.trace >= self.threshold - 1e-12:
            self.closed = True
            self.closed_at_s = time_s
        return True

    def trace_at(self, time_s: float) -> float:
        """The memory trace at a later time, without changing the state."""
        return self.trace * float(np.exp(-(time_s - self._last_update_s) / self.decay_tau_s))

    def run(self, touch_times_s) -> list[float]:
        """Apply touches in order; return the times at which action potentials fired."""
        return [float(t) for t in sorted(touch_times_s) if self.touch(float(t))]
