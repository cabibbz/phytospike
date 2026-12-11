import numpy as np
import pytest

import phytospike as ps
from phytospike.models import FitzHughNagumoCable, TrapCounter, ap_waveform, variation_potential


@pytest.fixture(scope="module")
def cable():
    # Long enough for the pulse (about 60 mm at half height) to develop fully.
    return FitzHughNagumoCable(length_mm=400.0, velocity_mm_s=30.0, half_width_s=2.0)


def halfmax_time(t, v):
    k = np.flatnonzero(v >= 0.5 * v.max())[0]
    return np.interp(0.5 * v.max(), [v[k - 1], v[k]], [t[k - 1], t[k]])


def test_ap_waveform_peaks_at_one():
    t = np.arange(-1, 20, 1e-3)
    w = ap_waveform(t, 0.25, 1.6)
    assert w.max() == pytest.approx(1.0, abs=1e-4) and w[t < 0].max() == 0
    assert t[np.argmax(w)] == pytest.approx(np.log(1.6 / 0.25) * 0.25 * 1.6 / 1.35, abs=2e-3)
    with pytest.raises(ValueError):
        ap_waveform(t, 2.0, 1.0)


def test_cable_propagates_at_the_calibrated_velocity_and_width(cable):
    t, v = cable.clear().stimulate(1.0, 0.0).run(16.0, electrodes_mm=(150.0, 200.0, 250.0), fs=200)
    times = [halfmax_time(t, row) for row in v]
    assert 50.0 / (times[1] - times[0]) == pytest.approx(30.0, rel=0.02)
    assert 50.0 / (times[2] - times[1]) == pytest.approx(30.0, rel=0.02)  # constant speed
    above = t[v[1] >= 0.5 * v[1].max()]
    assert above[-1] - above[0] == pytest.approx(2.0, rel=0.05)
    assert v[1].max() == pytest.approx(1.0, abs=0.02)


def test_cable_is_all_or_none(cable):
    def peak(strength):
        _, v = cable.clear().stimulate(1.0, 0.0, strength=strength).run(
            12.0, electrodes_mm=(200.0,), fs=100
        )
        return v[0].max()

    assert peak(0.02) < 0.05  # below threshold: nothing propagates
    strong, stronger = peak(0.5), peak(1.5)
    assert strong > 0.8
    assert stronger == pytest.approx(strong, rel=0.02)  # amplitude ignores stimulus strength


def test_cable_propagates_without_decrement(cable):
    _, v = cable.clear().stimulate(1.0, 0.0).run(16.0, electrodes_mm=(150.0, 300.0), fs=100)
    assert v[1].max() == pytest.approx(v[0].max(), rel=0.02)


def test_cable_is_refractory(cable):
    def n_pulses(gap_s):
        cable.clear().stimulate(1.0, 0.0).stimulate(1.0 + gap_s, 0.0)
        _, v = cable.run(1.0 + gap_s + 12.0, electrodes_mm=(200.0,), fs=100)
        above = v[0] > 0.5
        return int(np.sum(above[1:] & ~above[:-1]))

    assert n_pulses(1.5) == 1  # second stimulus falls in the refractory period
    assert n_pulses(25.0) == 2


def test_cable_validates_input(cable):
    with pytest.raises(ValueError):
        cable.run(5.0, electrodes_mm=(500.0,))
    with pytest.raises(ValueError):
        FitzHughNagumoCable(velocity_mm_s=-1)


def test_variation_potential_decrements_slows_and_broadens():
    t = np.arange(0, 900, 0.05)
    near, mid, far = (variation_potential(t, d) for d in (10.0, 30.0, 60.0))
    assert near.max() > mid.max() > far.max() > 0  # decrement
    t_near, t_mid, t_far = (halfmax_time(t, v) for v in (near, mid, far))
    v1, v2 = 20.0 / (t_mid - t_near), 30.0 / (t_far - t_mid)
    assert v2 < v1  # apparent velocity falls with distance

    def width(v):
        above = t[v >= 0.5 * v.max()]
        return above[-1] - above[0]

    assert width(far) > width(near)
    assert variation_potential(np.array([-5.0, 0.0]), 10.0).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        variation_potential(t, 0.0)


def test_flytrap_closes_on_two_touches_within_the_window():
    assert TrapCounter().run([0.0, 20.0]) == [0.0, 20.0]
    a, b, c = TrapCounter(), TrapCounter(), TrapCounter()
    a.run([0.0, 29.0])
    b.run([0.0, 31.0])
    c.run([0.0])
    assert a.closed and a.closed_at_s == 29.0
    assert not b.closed and not c.closed


def test_flytrap_ignores_slow_rain_and_refractory_touches():
    slow = TrapCounter()
    slow.run(np.arange(0, 400, 40.0))  # a drop every 40 s never closes it
    assert not slow.closed and slow.ap_count == 10
    fast = TrapCounter(refractory_s=1.0)
    assert fast.run([0.0, 0.2, 0.4]) == [0.0]  # one action potential, trap stays open
    assert not fast.closed


def test_flytrap_digestion_needs_more_action_potentials():
    trap = TrapCounter()
    trap.run([0, 5])
    assert trap.closed and not trap.digesting
    trap.run([10, 15, 20])
    assert trap.digesting and trap.ap_count == 5
    assert trap.trace_at(1000.0) < 1e-6
    with pytest.raises(ValueError):
        trap.touch(1.0)  # time must not run backwards


@pytest.mark.parametrize("method", ["halfmax", "xcorr"])
def test_estimate_lag_recovers_a_known_delay(method):
    fs = 100.0
    t = np.arange(0, 60, 1 / fs)
    a = ap_waveform(t - 20.0, 0.25, 1.6)
    b = ap_waveform(t - 21.337, 0.25, 1.6)
    res = ps.estimate_lag(a, b, fs, method=method)
    assert res["lag_s"] == pytest.approx(1.337, abs=0.01)
    assert ps.estimate_lag(b, a, fs, method=method)["lag_s"] == pytest.approx(-1.337, abs=0.01)


def test_estimate_lag_validates():
    with pytest.raises(ValueError):
        ps.estimate_lag(np.zeros(10), np.zeros(11), 10.0)
    with pytest.raises(ValueError):
        ps.estimate_lag(np.zeros(10), np.zeros(10), 10.0, method="guess")


@pytest.mark.parametrize("method", ["halfmax", "xcorr"])
def test_velocity_on_a_noisy_simulated_recording(method):
    errors = []
    for seed in range(8):
        rec, truth = ps.simulate_recording(
            60, 200.0, events=[{"time": 20.0}], species="mimosa", n_channels=2,
            spacing_mm=40.0, velocity_mm_s=25.0, noise_rms=0.05, seed=seed,
        )
        res = ps.propagation_velocity(rec, window=(15.0, 35.0), method=method)
        assert res["direction"] == "a->b"
        errors.append(res["velocity_mm_s"] / 25.0 - 1.0)
    assert np.median(np.abs(errors)) < 0.08
    assert abs(res["amplitude_ratio"] - 1.0) < 0.2


def test_velocity_on_the_excitable_cable(cable):
    t, v = cable.clear().stimulate(1.0, 0.0).run(16.0, electrodes_mm=(150.0, 250.0), fs=200)
    noisy = v + np.random.default_rng(0).normal(0, 0.02, v.shape)
    rec = ps.Recording(noisy, 200.0, positions_mm=[150.0, 250.0])
    res = ps.propagation_velocity(rec, method="xcorr")
    assert res["velocity_mm_s"] == pytest.approx(30.0, rel=0.05)
    assert res["amplitude_ratio"] == pytest.approx(1.0, abs=0.1)


def test_variation_potential_shows_decrement_in_a_recording():
    rec, truth = ps.simulate_recording(
        600, 20.0, events=[{"time": 30.0, "kind": "vp", "distance_mm": 15.0}],
        n_channels=2, spacing_mm=30.0, noise_rms=0.005, drift_rms=0.0, seed=0,
    )
    res = ps.propagation_velocity(rec, smooth_hz=None)
    assert res["direction"] == "a->b" and res["amplitude_ratio"] < 0.9
    lo, hi = ps.species.VARIATION_POTENTIAL_VELOCITY_MM_S
    assert lo <= res["velocity_mm_s"] <= hi


def test_velocity_argument_errors():
    rec = ps.Recording(np.zeros((2, 100)), 10.0)
    with pytest.raises(ValueError):
        ps.propagation_velocity(rec)  # no distance and no positions
    with pytest.raises(ValueError):
        ps.propagation_velocity(rec, 10.0, ch_a=0, ch_b=0)
    with pytest.raises(ValueError):
        ps.propagation_velocity(rec, -1.0)
