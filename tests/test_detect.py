import numpy as np
import pytest

import phytospike as ps
from phytospike.benchmark import score_detection
from phytospike.models import ap_waveform

FS = 100.0


def clean_ap(t0=30.0, amp=1.0, rise=0.25, decay=1.6, duration=90.0, noise=0.002, seed=0):
    t = np.arange(0, duration, 1 / FS)
    x = amp * ap_waveform(t - t0, rise, decay)
    return t, x + np.random.default_rng(seed).normal(0, noise, len(t))


def test_measures_a_known_waveform():
    rise, decay = 0.25, 1.6
    t, x = clean_ap(rise=rise, decay=decay)
    events = ps.detect_events(x, FS)
    assert len(events) == 1
    e = events[0]
    t_peak = np.log(decay / rise) * rise * decay / (decay - rise)
    assert e.peak_s == pytest.approx(30.0 + t_peak, abs=0.05)
    assert e.amplitude == pytest.approx(1.0, rel=0.03)
    assert e.polarity == 1 and not e.biphasic
    # Onset is where the wave crosses 10 % of its peak, a little after the true start.
    assert 30.0 <= e.onset_s <= 30.1
    # Half width from the analytic waveform.
    fine = np.arange(0, 20, 1e-4)
    w = ap_waveform(fine, rise, decay)
    above = fine[w >= 0.5]
    assert e.half_width_s == pytest.approx(above[-1] - above[0], rel=0.05)
    assert e.area == pytest.approx(np.trapezoid(w, fine), rel=0.1)
    assert e.snr > 100


def test_negative_events_and_polarity_filter():
    t, x = clean_ap(amp=-2.0)
    e = ps.detect_events(x, FS)[0]
    assert e.polarity == -1 and e.amplitude == pytest.approx(-2.0, rel=0.03)
    assert len(ps.detect_events(x, FS, polarity="positive")) == 0
    assert len(ps.detect_events(x, FS, polarity="negative")) == 1
    with pytest.raises(ValueError):
        ps.detect_events(x, FS, polarity="sideways")


@pytest.mark.parametrize("scale", [1e-3, 1.0, 4096.0])
def test_scale_invariance(scale):
    # Units must not matter: mV, volts or ADC counts give the same events.
    t, x = clean_ap(noise=0.02, seed=3)
    a = ps.detect_events(x, FS)
    b = ps.detect_events(x * scale + 7 * scale, FS)
    assert len(a) == len(b) == 1
    assert b[0].amplitude == pytest.approx(a[0].amplitude * scale, rel=1e-6)
    assert b[0].onset_s == pytest.approx(a[0].onset_s, abs=1e-6)
    assert b[0].snr == pytest.approx(a[0].snr, rel=1e-6)


def test_biphasic_event_is_one_event():
    t = np.arange(0, 60, 1 / FS)
    x = ap_waveform(t - 20, 0.2, 1.0) - 0.7 * ap_waveform(t - 22.5, 0.3, 1.5)
    x += np.random.default_rng(1).normal(0, 0.005, len(t))
    merged = ps.detect_events(x, FS, merge_gap_s=1.0)
    assert len(merged) == 1 and merged[0].biphasic
    assert merged[0].peak_to_peak > abs(merged[0].amplitude) * 1.3
    split = ps.detect_events(x, FS, merge_gap_s=1.0, merge_biphasic=False)
    assert len(split) == 2 and {e.polarity for e in split} == {1, -1}


def test_duration_and_amplitude_limits():
    t = np.arange(0, 120, 1 / FS)
    x = ap_waveform(t - 20, 0.05, 0.3) + 0.2 * ap_waveform(t - 70, 0.5, 4.0)
    x += np.random.default_rng(2).normal(0, 0.003, len(t))
    assert len(ps.detect_events(x, FS)) == 2
    assert len(ps.detect_events(x, FS, max_duration_s=3.0)) == 1
    assert len(ps.detect_events(x, FS, min_duration_s=3.0)) == 1
    only_big = ps.detect_events(x, FS, min_amplitude=0.5)
    assert len(only_big) == 1 and only_big[0].onset_s < 30


def test_finds_events_on_heavy_drift():
    rec, truth = ps.simulate_recording(
        240, FS, events=5, species="mimosa", noise_rms=0.1, drift_rms=3.0, seed=11
    )
    score = score_detection(ps.detect_events(rec, species="mimosa"), truth)
    assert score["recall"] == 1.0 and score["fp"] <= 1
    assert abs(score["amplitude_rel_error"]) < 0.15


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
def test_few_false_alarms_on_event_free_noise(beta):
    n = 0
    for seed in range(12):
        rec, _ = ps.simulate_recording(
            240, FS, events=0, noise_rms=0.1, noise_beta=beta, drift_rms=1.0, seed=seed
        )
        n += len(ps.detect_events(rec))
    assert n <= 3  # 48 minutes of noise


def test_pops_are_labelled_artifacts():
    rec, truth = ps.simulate_recording(
        240, FS, events=4, species="mimosa", noise_rms=0.05, pops_per_min=3.0, seed=5
    )
    events = ps.classify_events(ps.detect_events(rec, species="mimosa"), species="mimosa")
    kept = ps.EventTable([e for e in events if e.label != "artifact"])
    assert (events.column("label") == "artifact").sum() >= 3
    score = score_detection(kept, truth)
    assert score["recall"] == 1.0 and score["fp"] <= 1


def test_multichannel_and_channel_selection():
    rec, truth = ps.simulate_recording(120, FS, events=2, species="mimosa", n_channels=3, seed=4)
    events = ps.detect_events(rec, species="mimosa")
    assert sorted(set(events.column("channel"))) == [0, 1, 2]
    assert len(events.noise_sigma) == 3
    only = ps.detect_events(rec, species="mimosa", channels=["ch2"])
    assert set(only.column("channel")) == {2} and np.isnan(only.noise_sigma[0])


def test_known_noise_level_and_noise_interval():
    t, x = clean_ap(noise=0.05, seed=8)
    assert len(ps.detect_events(x, FS, noise_sigma=10.0)) == 0  # threshold far above the event
    a = ps.detect_events(x, FS, noise_interval=(0.0, 20.0))
    assert len(a) == 1 and a.noise_sigma[0] > 0


def test_flat_and_tiny_inputs_do_not_crash():
    assert len(ps.detect_events(np.zeros(5000), FS)) == 0
    assert len(ps.detect_events(np.ones(40), FS)) == 0
    with pytest.raises(ValueError):
        ps.detect_events(np.zeros(100))  # fs missing
    with pytest.raises(ValueError):
        ps.detect_events(np.zeros(100), FS, threshold=0)


def test_species_presets_and_unknown_species():
    rec, truth = ps.simulate_recording(900, FS, events=4, species="generic", seed=2)
    assert score_detection(ps.detect_events(rec, species="generic"), truth)["recall"] == 1.0
    with pytest.raises(KeyError):
        ps.detect_events(rec, species="triffid")


def test_classification_by_time_scale():
    t = np.arange(0, 1800, 1 / FS)
    x = ap_waveform(t - 20, 0.1, 0.6)  # about 0.6 s wide
    x += ap_waveform(t - 300, 15.0, 60.0)  # about a minute wide
    x[100000:100003] += 30.0  # a pop
    x += np.random.default_rng(0).normal(0, 0.02, len(t))
    events = ps.classify_events(
        # min_duration_s=0 keeps the pop, which the default 0.1 s would silently drop.
        ps.detect_events(x, FS, baseline_window_s=900, min_amplitude=0.2, min_duration_s=0.0)
    )
    labels = [e.label for e in events]
    assert labels == ["ap_like", "slow_wave", "artifact"]
    # A flytrap profile does not accept a 60 s wave as an action potential.
    assert ps.classify_events(events, species="dionaea")[1].label == "slow_wave"


def test_amplitude_stereotypy_separates_all_or_none_from_graded():
    rng = np.random.default_rng(0)

    def table(amps):
        return ps.EventTable(
            [ps.Event(0, i, i, i + 1, a, a, 1, 0.1, 0.5, 1, 1, 10, 1) for i, a in enumerate(amps)]
        )

    all_or_none = ps.amplitude_stereotypy(table(1.0 + rng.normal(0, 0.05, 20)))
    graded = ps.amplitude_stereotypy(table(rng.uniform(0.2, 2.0, 20)))
    assert all_or_none < 0.1 < 0.3 < graded
    assert np.isnan(ps.amplitude_stereotypy(table([1.0, 1.1])))


def test_event_table_api(tmp_path):
    rec, _ = ps.simulate_recording(120, FS, events=3, species="mimosa", n_channels=2, seed=1)
    events = ps.detect_events(rec, species="mimosa")
    assert len(events[:2]) == 2 and isinstance(events[0], ps.Event)
    assert np.all(np.diff(events.column("onset_s")) >= 0)
    assert len(events.where(channel=0)) + len(events.where(channel=1)) == len(events)
    assert "onset_s" in events.summary() and ps.EventTable().summary() == "no events"
    with pytest.raises(KeyError):
        events.column("nope")
    path = tmp_path / "events.csv"
    events.to_csv(path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].split(",") == list(ps.EventTable.columns) and len(lines) == len(events) + 1


@pytest.mark.parametrize("species,noise", [("dionaea", 0.1), ("mimosa", 0.1), ("mimosa", 0.2)])
def test_benchmark_f1_stays_high(species, noise):
    tot = {"tp": 0, "fp": 0, "fn": 0}
    for seed in range(10):
        rec, truth = ps.simulate_recording(
            240, FS, events=5, species=species, noise_rms=noise, drift_rms=1.0, seed=100 + seed
        )
        sc = score_detection(ps.detect_events(rec, species=species), truth)
        for k in tot:
            tot[k] += sc[k]
    precision = tot["tp"] / (tot["tp"] + tot["fp"])
    recall = tot["tp"] / (tot["tp"] + tot["fn"])
    assert precision >= 0.9 and recall >= 0.95
