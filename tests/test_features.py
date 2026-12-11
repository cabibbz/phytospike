import numpy as np
import pytest

import phytospike as ps
from phytospike import features as ft

FS = 100.0


@pytest.mark.parametrize("beta,alpha", [(0.0, 0.5), (1.0, 1.0), (2.0, 1.5)])
def test_spectral_slope_and_dfa_on_coloured_noise(beta, alpha):
    slopes, alphas = [], []
    for seed in range(6):
        x = ps.colored_noise(12000, beta, np.random.default_rng(seed))
        slopes.append(ft.psd_slope(x, FS))
        alphas.append(ft.dfa(x))
    assert np.mean(slopes) == pytest.approx(beta, abs=0.12)
    assert np.mean(alphas) == pytest.approx(alpha, abs=0.08)


def test_band_power_of_a_sine_lands_in_its_band():
    t = np.arange(0, 300, 1 / FS)
    amp = 3.0
    powers = ft.band_powers(amp * np.sin(2 * np.pi * 2.0 * t), FS)
    assert powers["delta"] == pytest.approx(amp**2 / 2, rel=0.05)  # 2 Hz is in 0.5 to 4 Hz
    others = sum(v for k, v in powers.items() if k != "delta")
    assert others < 0.01 * powers["delta"]


def test_band_powers_are_nan_when_unresolvable():
    short = np.random.default_rng(0).normal(size=1000)  # 10 s cannot resolve 0.01 Hz
    assert np.isnan(ft.band_powers(short, FS)["ulf"])
    slow = np.random.default_rng(0).normal(size=4000)
    assert np.isnan(ft.band_powers(slow, 10.0)["alpha"])  # 8 Hz is above Nyquist at 10 Hz
    custom = ft.band_powers(slow, 10.0, {"mine": (0.5, 2.0)})
    assert list(custom) == ["mine"] and custom["mine"] > 0


def test_entropies_rank_regular_below_random(rng):
    t = np.arange(2000) / FS
    sine = np.sin(2 * np.pi * 1.0 * t)
    noise = rng.normal(size=2000)
    assert ft.sample_entropy(sine) < 0.3 < 1.5 < ft.sample_entropy(noise)
    assert ft.approximate_entropy(sine) < 0.3 < 1.2 < ft.approximate_entropy(noise)
    assert ft.spectral_entropy(sine, FS) < 0.2 < 0.9 < ft.spectral_entropy(noise, FS)


def test_sample_entropy_matches_a_brute_force_implementation(rng):
    x = rng.normal(size=300)
    m, r = 2, 0.2 * np.std(x)

    def count(mm):
        n = len(x) - m
        c = 0
        for i in range(n):
            for j in range(n):
                if i != j and np.max(np.abs(x[i : i + mm] - x[j : j + mm])) <= r:
                    c += 1
        return c

    assert ft.sample_entropy(x, m=m) == pytest.approx(-np.log(count(m + 1) / count(m)), rel=1e-9)


def test_entropy_is_scale_invariant_and_handles_degenerate_input(rng):
    x = rng.normal(size=800)
    assert ft.sample_entropy(x * 1000 + 5) == pytest.approx(ft.sample_entropy(x), rel=1e-9)
    assert np.isnan(ft.sample_entropy(np.ones(100)))
    assert np.isnan(ft.approximate_entropy(np.ones(100)))
    assert np.isnan(ft.dfa(np.arange(10.0)))


def test_hjorth_mobility_of_a_sine():
    f = 2.0
    t = np.arange(0, 60, 1 / FS)
    activity, mobility, complexity = ft.hjorth(np.sin(2 * np.pi * f * t))
    assert activity == pytest.approx(0.5, rel=0.01)
    assert mobility == pytest.approx(2 * np.sin(np.pi * f / FS), rel=0.01)
    assert complexity == pytest.approx(1.0, rel=0.01)


def test_feature_dict_is_complete_and_finite(rng):
    x = ps.colored_noise(60000, 1.0, rng)  # 10 minutes
    f = ps.electrome_features(x, FS)
    expected = {
        "mean", "std", "skewness", "kurtosis", "range", "iqr", "line_length",
        "zero_crossing_rate", "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
        "psd_slope", "spectral_entropy", "dfa_alpha", "sample_entropy", "approximate_entropy",
    }
    assert expected <= set(f)
    assert all(np.isfinite(v) for v in f.values())
    rel = [v for k, v in f.items() if k.startswith("relpower_")]
    assert sum(rel) == pytest.approx(1.0)
    assert "sample_entropy" not in ps.electrome_features(x, FS, entropy=False)
    with pytest.raises(ValueError):
        ps.electrome_features(np.zeros((2, 100)), FS)
    with pytest.raises(ValueError):
        ps.electrome_features(np.zeros(5), FS)


def test_windowed_features_separate_two_regimes(rng):
    # First half white noise, second half Brownian: the windows must tell them apart.
    white = ps.colored_noise(12000, 0.0, rng)
    brown = ps.colored_noise(12000, 2.0, rng)
    rec = ps.Recording(np.concatenate([white, brown]), FS)
    rows = ps.windowed_features(rec, window_s=30.0, entropy=False)
    assert len(rows) == 8 and rows[0]["t_start"] == 0.0 and rows[-1]["t_end"] == 240.0
    slopes = np.array([r["psd_slope"] for r in rows])
    assert slopes[:4].max() < 0.5 < 1.5 < slopes[4:].min()
    assert len(ps.windowed_features(rec, 30.0, step_s=15.0, entropy=False)) == 15
    with pytest.raises(ValueError):
        ps.windowed_features(rec, 0.0)
