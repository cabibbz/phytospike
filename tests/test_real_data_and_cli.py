"""Checks on real recordings (Madariaga et al. 2024, CC BY 4.0) and on the command line."""

import json

import numpy as np
import pytest

import phytospike as ps
from phytospike.cli import main


@pytest.mark.parametrize("name", ps.datasets.SAMPLES)
def test_samples_load(name):
    rec = ps.load_sample(name)
    assert rec.fs == 100.0 and rec.duration > 20 and rec.markers
    assert rec.units == "counts" and "source_file" in rec.meta
    with pytest.raises(KeyError):
        ps.load_sample("cactus")


def test_mimosa_answers_the_tap():
    rec = ps.load_sample("mimosa_tap")
    tap = rec.marker_times()[0]
    events = ps.classify_events(ps.detect_events(rec, species="mimosa"), species="mimosa")
    after = [e for e in events.where(channel=0) if e.onset_s >= tap]
    response = max(after, key=lambda e: abs(e.amplitude))
    assert 0.5 < response.onset_s - tap < 3.0  # the plant takes about a second to answer
    assert response.snr > 50 and response.label == "ap_like"
    assert 1.0 < response.duration_s < 10.0
    before = [e for e in events.where(channel=0) if e.onset_s < tap]
    assert all(abs(e.amplitude) < 0.2 * abs(response.amplitude) for e in before)


def test_sundew_slow_wave_travels_at_millimetres_per_second():
    rec = ps.load_sample("drosera_fire")
    assert rec.positions_mm == [0.0, 17.84]
    a = ps.propagation_velocity(rec, method="halfmax")
    b = ps.propagation_velocity(rec, method="xcorr")
    for res in (a, b):
        assert res["direction"] == "a->b"
        assert 3.0 < res["velocity_mm_s"] < 12.0
    assert a["velocity_mm_s"] == pytest.approx(b["velocity_mm_s"], rel=0.15)  # methods agree
    assert b["correlation"] > 0.9


def test_flytrap_recording_has_events_on_the_flytrap_time_scale():
    rec = ps.load_sample("dionaea_touch")
    events = ps.classify_events(ps.detect_events(rec, species="dionaea"), species="dionaea")
    widths = events.column("half_width_s")
    assert len(events) >= 5 and 0.1 < np.median(widths) < 2.0


def test_online_detector_on_the_real_mimosa_recording():
    rec = ps.load_sample("mimosa_tap")
    tap = rec.marker_times()[0]
    det = ps.OnlineDetector(rec.fs)
    events = [e for chunk in ps.replay(rec) for e in det.process(chunk)]
    biggest = max(events, key=lambda e: abs(e.amplitude))
    assert 0.5 < biggest.onset_s - tap < 3.0


def test_cli_info_detect_and_demo(tmp_path, capsys):
    assert main(["info", "sample:mimosa_tap"]) == 0
    assert "2 ch" in capsys.readouterr().out
    csv_path, png_path = tmp_path / "ev.csv", tmp_path / "ev.png"
    assert main(["detect", "sample:mimosa_tap", "--species", "mimosa", "--csv", str(csv_path),
                 "--plot", str(png_path)]) == 0
    assert "onset_s" in capsys.readouterr().out
    assert csv_path.read_text(encoding="utf-8").startswith("channel,onset_s")
    assert png_path.stat().st_size > 5000
    assert main(["detect", "sample:mimosa_tap", "--json"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), list)
    assert main(["demo"]) == 0
    assert "answered" in capsys.readouterr().out


def test_cli_simulate_then_analyse(tmp_path, capsys):
    wav = tmp_path / "sim.wav"
    assert main(["simulate", str(wav), "--species", "mimosa", "--events", "3", "--channels",
                 "2", "--seed", "1"]) == 0
    assert main(["detect", str(wav), "--species", "mimosa", "--resample", "0"]) == 0
    assert "6 events" in capsys.readouterr().out.split("wrote")[-1]
    assert main(["velocity", str(wav), "--distance-mm", "20", "--window", "0", "60"]) in (0, 2)
    csv = tmp_path / "sim.csv"
    assert main(["simulate", str(csv), "--duration", "200", "--seed", "2"]) == 0
    capsys.readouterr()
    assert main(["features", str(csv), "--window", "60", "--fast"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("t_start,t_end,mean") and len(lines) == 4


def test_cli_reports_errors_without_a_traceback(tmp_path, capsys):
    assert main(["info", str(tmp_path / "missing.wav")]) == 2
    assert "error" in capsys.readouterr().err
    assert main(["velocity", "sample:dionaea_touch", "--distance-mm", "10"]) == 2
    short = tmp_path / "short.csv"
    short.write_text("1\n2\n3\n4\n", encoding="utf-8")
    assert main(["features", str(short), "--fs", "1", "--trim", "0"]) == 1
