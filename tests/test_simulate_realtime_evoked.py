import numpy as np
import pytest

import phytospike as ps
from phytospike import evoked
from phytospike.models import ap_waveform

FS = 100.0


def test_simulation_is_reproducible_and_consistent():
    a, ta = ps.simulate_recording(120, FS, events=3, n_channels=2, seed=7)
    b, tb = ps.simulate_recording(120, FS, events=3, n_channels=2, seed=7)
    c, _ = ps.simulate_recording(120, FS, events=3, n_channels=2, seed=8)
    assert np.array_equal(a.data, b.data) and ta == tb
    assert not np.array_equal(a.data, c.data)
    assert a.data.shape == (2, 12000) and len(ta) == 6 and len(a.markers) == 3
    assert a.positions_mm == [0.0, 20.0] and a.meta["simulated"]


def test_simulated_arrival_times_follow_the_velocity():
    rec, truth = ps.simulate_recording(
        60, FS, events=[{"time": 10.0}], species="mimosa", n_channels=3, spacing_mm=25.0,
        velocity_mm_s=50.0, seed=0,
    )
    assert [tr["onset_s"] for tr in truth] == pytest.approx([10.0, 10.5, 11.0])


def test_simulated_noise_has_the_requested_level_and_colour():
    rec, _ = ps.simulate_recording(
        600, FS, events=0, noise_rms=0.2, noise_beta=1.0, drift_rms=0.0, seed=3
    )
    assert rec.data.std() == pytest.approx(0.2, rel=0.02)
    assert ps.features.psd_slope(rec.data[0], FS) == pytest.approx(1.0, abs=0.2)


def test_simulated_mains_and_argument_checks():
    rec, _ = ps.simulate_recording(
        20, 500.0, events=0, noise_rms=0.0, drift_rms=0.0, mains_hz=50.0, mains_amplitude=1.0,
        seed=0,
    )
    spectrum = np.abs(np.fft.rfft(rec.data[0]))
    assert np.fft.rfftfreq(rec.n_samples, 1 / 500.0)[np.argmax(spectrum)] == pytest.approx(50.0)
    assert rec.notch(50.0).data[0, 1000:-1000].std() < 0.02
    with pytest.raises(ValueError):
        ps.simulate_recording(20, 80.0, mains_hz=50.0, mains_amplitude=1.0)
    with pytest.raises(ValueError):
        ps.simulate_recording(60, FS, events=[{"time": 5.0, "kind": "nonsense"}])
    with pytest.raises(ValueError):
        ps.simulate_recording(5, FS, events=3, species="generic")


def test_colored_noise_is_normalised(rng):
    x = ps.colored_noise(5000, 1.5, rng)
    assert x.std() == pytest.approx(1.0) and abs(x.mean()) < 1e-9
    assert len(ps.colored_noise(1)) == 1


def stream(rec, **kw):
    det = ps.OnlineDetector(rec.fs, **kw)
    events = []
    for chunk in ps.replay(rec, chunk_s=0.25):
        events += det.process(chunk)
    return det, events


def test_online_detector_agrees_with_offline():
    rec, truth = ps.simulate_recording(
        300, FS, events=6, species="mimosa", noise_rms=0.05, drift_rms=0.5, seed=21
    )
    _, online = stream(rec)
    assert len(online) == len(truth) == 6
    for ev, tr in zip(online, truth, strict=False):
        assert abs(ev.onset_s - tr["onset_s"]) < 0.5
        assert ev.amplitude == pytest.approx(tr["amplitude"], rel=0.25)
        assert ev.polarity == 1 and ev.duration_s > 0.5


def test_online_detector_reports_onsets_promptly():
    rec, truth = ps.simulate_recording(
        120, FS, events=[{"time": 40.0}, {"time": 90.0}], species="dionaea", noise_rms=0.03,
        drift_rms=0.2, seed=2,
    )
    seen = []
    det = ps.OnlineDetector(FS, min_duration_s=0.1, on_onset=lambda t, sign: seen.append(i_now[0]))
    i_now = [0.0]
    for k, x in enumerate(rec.data[0]):
        i_now[0] = k / FS
        det.process(x)
    assert len(seen) == 2
    for wall, tr in zip(seen, truth, strict=False):
        assert 0.0 < wall - tr["onset_s"] < 0.5  # decided within half a second of the start


def test_online_detector_is_independent_of_chunk_size():
    rec, _ = ps.simulate_recording(200, FS, events=4, species="mimosa", seed=5)
    a = ps.OnlineDetector(FS)
    by_sample = [e for x in rec.data[0] for e in a.process(x)]
    b = ps.OnlineDetector(FS)
    by_chunk = b.process(rec.data[0])
    assert [(e.onset_s, e.offset_s, e.amplitude) for e in by_sample] == [
        (e.onset_s, e.offset_s, e.amplitude) for e in by_chunk
    ]
    assert len(by_chunk) == 4


def test_online_detector_rejects_pops_and_survives_a_baseline_step(rng):
    x = rng.normal(0, 0.05, 30000)
    x[8000] += 2.0  # one-sample pop, 40 times the noise
    x[15000:] += 4.0  # the electrode is nudged: a permanent step
    x[25000:25400] += ap_waveform(np.arange(400) / FS, 0.25, 1.0) * 2.0
    det = ps.OnlineDetector(FS, max_event_s=20.0)
    events = det.process(x)
    assert len(events) == 1 and 249.5 < events[0].onset_s < 251.0
    assert det.baseline == pytest.approx(4.0, abs=0.2)  # re-centred after the step
    # sigma describes the smoothed signal: white noise of 0.05 shrinks by sqrt(a / (2 - a)).
    a = 1 - np.exp(-1 / (0.05 * FS))
    assert det.sigma == pytest.approx(0.05 * np.sqrt(a / (2 - a)), rel=0.3)


def test_online_detector_ignores_nan_and_validates():
    det = ps.OnlineDetector(FS)
    assert det.process([0.0, float("nan"), 0.0]) == []
    det.reset()
    with pytest.raises(ValueError):
        ps.OnlineDetector(0.0)


def test_epochs_average_recovers_the_response():
    stim_times = [20.0, 60.0, 100.0, 140.0]
    rec, _ = ps.simulate_recording(
        180, FS, events=[{"time": s} for s in stim_times], species="mimosa", noise_rms=0.2,
        drift_rms=0.0, seed=0,
    )
    t, segs = evoked.epochs(rec, tmin=-5.0, tmax=15.0)
    assert segs.shape == (4, 2000) and t[0] == -5.0
    mean = segs.mean(axis=0)
    assert mean.max() == pytest.approx(1.0, abs=0.25) and 0.0 < t[np.argmax(mean)] < 2.0
    # Windows that run off the recording are dropped, not padded.
    assert evoked.epochs(rec, times=[1.0, 60.0, 179.0])[1].shape[0] == 1
    with pytest.raises(ValueError):
        evoked.epochs(rec, tmin=5.0, tmax=5.0)


def test_response_rate_detects_stimulus_locking_and_rejects_random_times():
    stim = np.arange(30.0, 570.0, 60.0)
    rec, _ = ps.simulate_recording(
        600, FS, events=[{"time": s} for s in stim], species="mimosa", noise_rms=0.05, seed=4
    )
    events = ps.detect_events(rec, species="mimosa")
    # Smoothing can put an onset a few hundredths of a second before the stimulus.
    locked = evoked.response_rate(events, stim, rec.duration, window=(-0.2, 5.0))
    assert locked["n_stimuli"] == 9 and locked["rate"] == 1.0
    assert locked["p_value"] < 1e-6 and locked["median_latency_s"] < 0.2
    shifted = evoked.response_rate(events, stim + 25.0, rec.duration, window=(0.0, 5.0))
    assert shifted["rate"] == 0.0 and shifted["p_value"] == 1.0
    assert np.isnan(evoked.response_latencies(events, [300.0 + 25.0], (0.0, 5.0))[0])
