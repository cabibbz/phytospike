import numpy as np
import pytest

from phytospike import preprocess as pp


def test_robust_sigma_ignores_outliers(rng):
    x = rng.normal(0, 2.0, 20000)
    x[:400] += 500.0  # 2 % gross outliers
    assert pp.robust_sigma(x) == pytest.approx(2.0, rel=0.06)
    assert np.std(x) > 30


def test_resample_preserves_a_slow_sine():
    fs, f = 1000.0, 2.0
    t = np.arange(0, 10, 1 / fs)
    y = pp.resample(np.sin(2 * np.pi * f * t), fs, 100.0)
    t2 = np.arange(len(y)) / 100.0
    assert len(y) == 1000
    assert np.max(np.abs(y[50:-50] - np.sin(2 * np.pi * f * t2[50:-50]))) < 1e-3


def test_resample_removes_content_above_new_nyquist():
    fs = 1000.0
    t = np.arange(0, 10, 1 / fs)
    y = pp.resample(np.sin(2 * np.pi * 180 * t), fs, 100.0)
    assert np.std(y[50:-50]) < 0.01  # would alias to 20 Hz without the filter


def test_notch_removes_mains_and_keeps_signal():
    fs = 500.0
    t = np.arange(0, 20, 1 / fs)
    slow = np.sin(2 * np.pi * 0.5 * t)
    y = pp.notch(slow + 0.8 * np.sin(2 * np.pi * 50 * t), fs, 50.0)
    assert np.std(y[500:-500] - slow[500:-500]) < 0.02
    assert np.array_equal(pp.notch(slow, 80.0, 50.0), slow)  # above Nyquist: untouched


@pytest.mark.parametrize("fn", [pp.lowpass, pp.highpass])
def test_filters_reject_bad_cutoffs(fn):
    with pytest.raises(ValueError):
        fn(np.zeros(100), 100.0, 60.0)


def test_rolling_median_ignores_short_pulses():
    fs = 100.0
    x = np.full(6000, 3.0)
    x[2000:2300] += 10.0  # a 3 s pulse inside a 20 s window
    assert np.allclose(pp.rolling_median(x, fs, 20.0), 3.0)


def test_rolling_median_matches_exact_filter_when_not_decimated(rng):
    from scipy.ndimage import median_filter

    x = rng.normal(size=500)
    assert np.allclose(pp.rolling_median(x, 1.0, 21), median_filter(x, 21, mode="nearest"))


def test_smooth_baseline_is_exact_for_a_parabola():
    t = np.arange(0, 120, 0.01)
    x = 0.002 * (t - 50) ** 2 - 3.0
    assert np.max(np.abs(pp.smooth_baseline(x, 100.0, 30.0) - x)) < 5e-3


def test_rolling_median_is_biased_on_curved_drift_but_robust_baseline_is_not(rng):
    # The reason the detector does not use a plain rolling median.
    fs = 100.0
    t = np.arange(0, 240, 1 / fs)
    drift = 1.5 * np.sin(2 * np.pi * t / 80.0)
    x = drift + rng.normal(0, 0.01, len(t))
    median_bias = np.max(np.abs(pp.rolling_median(x, fs, 30.0) - drift)[3000:-3000])
    base, _ = pp.robust_baseline(x, fs, 30.0)
    robust_bias = np.max(np.abs(base - drift)[3000:-3000])
    assert median_bias > 0.1
    assert robust_bias < 0.02


def test_robust_baseline_passes_under_an_event(rng):
    fs = 100.0
    t = np.arange(0, 120, 1 / fs)
    drift = 0.01 * t + 0.5 * np.sin(2 * np.pi * t / 150.0)
    event = np.where((t > 60) & (t < 64), 2.0, 0.0)
    x = drift + event + rng.normal(0, 0.02, len(t))
    base, quiet = pp.robust_baseline(x, fs, 30.0)
    assert np.max(np.abs(base - drift)) < 0.08  # a smooth fit alone is pulled by 0.2 or more
    assert not quiet[6100:6300].any() and quiet[:5000].mean() > 0.95
    naive = pp.smooth_baseline(x, fs, 30.0)
    assert np.max(np.abs(naive - drift)) > 2 * np.max(np.abs(base - drift))


def test_excursion_mask_grows_to_the_foot_of_the_event():
    y = np.zeros(1000)
    y[400:500] = np.hanning(100) * 10.0
    mask = pp.excursion_mask(y, 100.0, sigma=0.5, k=3.0, pad_s=0.0)
    assert mask[450] and not mask[380] and not mask[520]
    assert 70 <= mask.sum() <= 90  # where the Hann window exceeds 10 % of its peak


@pytest.mark.parametrize("method", ["robust", "median", "smooth", "linear", "constant", "none"])
def test_baseline_methods_keep_shape(method, rng):
    x = rng.normal(size=(2, 3000)) + np.linspace(0, 5, 3000)
    assert pp.baseline(x, 100.0, method=method, window_s=10.0).shape == x.shape


def test_baseline_unknown_method():
    with pytest.raises(ValueError):
        pp.baseline(np.zeros(100), 10.0, method="magic")
