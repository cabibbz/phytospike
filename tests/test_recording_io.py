import wave

import numpy as np
import pytest

import phytospike as ps


def make(n_ch=2, n=1000, fs=100.0):
    data = np.arange(n_ch * n, dtype=float).reshape(n_ch, n)
    return ps.Recording(data, fs, markers=[("a", 1.0), ("b", 5.0), ("a", 9.5)])


def test_basic_properties():
    rec = make()
    assert (rec.n_channels, rec.n_samples, rec.duration) == (2, 1000, 10.0)
    assert rec.ch_names == ["ch0", "ch1"]
    assert rec.times[-1] == pytest.approx(9.99)
    assert "2 ch" in repr(rec)


def test_one_dimensional_input_becomes_one_channel():
    assert ps.Recording(np.zeros(50), 10).data.shape == (1, 50)


@pytest.mark.parametrize("bad_fs", [0, -5, float("nan")])
def test_rejects_bad_sampling_rate(bad_fs):
    with pytest.raises(ValueError):
        ps.Recording(np.zeros(10), bad_fs)


def test_rejects_wrong_channel_name_count():
    with pytest.raises(ValueError):
        ps.Recording(np.zeros((2, 10)), 10, ch_names=["only one"])


def test_pick_keeps_names_and_positions():
    # Regression: pick() used to pass all channel names to the smaller recording and crash.
    rec = make()
    rec.positions_mm = [0.0, 20.0]
    one = rec.pick(1)
    assert one.n_channels == 1 and one.ch_names == ["ch1"] and one.positions_mm == [20.0]
    assert np.array_equal(one.data[0], rec.data[1])
    assert rec.pick(["ch1", "ch0"]).ch_names == ["ch1", "ch0"]
    with pytest.raises(KeyError):
        rec.pick("nope")
    with pytest.raises(IndexError):
        rec.pick(7)


def test_crop_shifts_markers():
    rec = make().crop(4.0, 9.0)
    assert rec.duration == pytest.approx(5.0)
    assert [(m.label, m.time) for m in rec.markers] == [("b", 1.0)]
    with pytest.raises(ValueError):
        make().crop(5.0, 5.0)


def test_trim_edges_and_marker_times():
    rec = make()
    assert rec.trim_edges(1.0).duration == pytest.approx(8.0)
    assert rec.marker_times("a").tolist() == [1.0, 9.5]
    assert len(rec.marker_times()) == 3
    with pytest.raises(ValueError):
        rec.trim_edges(6.0)


def test_processing_returns_new_objects():
    rec = make()
    out = rec.resample(50.0)
    assert out.fs == 50.0 and out.n_samples == 500 and rec.n_samples == 1000
    assert rec.detrend("linear").data.std() < 1e-6  # the data are straight lines


def test_wav_roundtrip_with_markers(tmp_path, rng):
    rec = ps.Recording(rng.normal(size=(2, 800)), 200.0, markers=[("1", 0.5), ("tap", 2.25)])
    path = tmp_path / "rec.wav"
    scale = ps.write_wav(rec, path)
    back = ps.read_byb(path, scale=scale)
    assert back.fs == 200.0 and back.data.shape == (2, 800)
    assert np.max(np.abs(back.data - rec.data)) <= scale  # 16-bit quantisation
    assert [(m.label, m.time) for m in back.markers] == [("1", 0.5), ("tap", 2.25)]


def test_byb_event_file_ignores_spikerecorder_settings(tmp_path):
    path = tmp_path / "BYB_Recording.wav"
    ps.write_wav(ps.Recording(np.zeros(1000), 100.0), path)
    (tmp_path / "BYB_Recording-events.txt").write_text(
        "# Marker IDs can be arbitrary strings.\n# Marker ID,\tTime (in s)\n"
        "1,\t2.5000\n_ch0_neuron0,\t3.0\n_neuron0threshhig2160,\t0.0000\n2,\t99.0\nbad line\n",
        encoding="utf-8",
    )
    rec = ps.read_byb(path)
    assert [(m.label, m.time) for m in rec.markers] == [("1", 2.5)]  # 99 s is past the end
    assert "_ch0_neuron0" in rec.meta["spikerecorder_settings"]


def test_reads_24_bit_wav(tmp_path):
    values = np.array([0, 1, -1, 8388607, -8388608, 1000, -1000], dtype=np.int32)
    raw = b"".join(int(v & 0xFFFFFF).to_bytes(3, "little") for v in values)
    path = tmp_path / "x.wav"
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(3)
        fh.setframerate(1000)
        fh.writeframes(raw)
    assert ps.read_wav(path).data[0].tolist() == values.tolist()


def test_csv_variants(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("time_s,leaf,stem\n0.00,1,10\n0.01,2,20\n0.02,3,30\n", encoding="utf-8")
    rec = ps.read_csv(a)
    assert rec.fs == pytest.approx(100.0) and rec.ch_names == ["leaf", "stem"]
    assert rec.data.tolist() == [[1, 2, 3], [10, 20, 30]]

    b = tmp_path / "b.txt"
    b.write_text("512\n513\nnot a number\n515\n", encoding="utf-8")
    assert ps.read(b, fs=10).data.tolist() == [[512, 513, 515]]
    with pytest.raises(ValueError):
        ps.read_csv(b)  # no fs and no time column

    c = tmp_path / "c.tsv"
    c.write_text("1\t2\n3\t4\n", encoding="utf-8")
    assert ps.read_csv(c, fs=1).data.shape == (2, 2)


def test_csv_roundtrip(tmp_path, rng):
    rec = ps.Recording(rng.normal(size=(2, 50)), 25.0, ch_names=["a", "b"])
    path = tmp_path / "out.csv"
    ps.write_csv(rec, path)
    back = ps.read_csv(path)
    assert back.fs == pytest.approx(25.0) and back.ch_names == ["a", "b"]
    assert np.allclose(back.data, rec.data, rtol=1e-4, atol=1e-6)


def test_unknown_extension():
    with pytest.raises(ValueError):
        ps.read("recording.edf")
