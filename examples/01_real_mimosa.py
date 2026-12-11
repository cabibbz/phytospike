"""Detect a real plant's answer to a tap, and measure a real conduction velocity.

Run:  python examples/01_real_mimosa.py
Writes docs/img/mimosa.png and docs/img/drosera.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import phytospike as ps
from phytospike.viz import plot_recording

out = Path(__file__).resolve().parents[1] / "docs" / "img"
out.mkdir(parents=True, exist_ok=True)

# --- Mimosa pudica, leaf tapped once -------------------------------------------------
rec = ps.load_sample("mimosa_tap").pick(0)
events = ps.classify_events(ps.detect_events(rec, species="mimosa"), species="mimosa")
tap = rec.marker_times()[0]
response = max((e for e in events if e.onset_s >= tap), key=lambda e: abs(e.amplitude))
print(events.summary())
print(f"\nTap at {tap:.2f} s; the plant answered {response.onset_s - tap:.2f} s later with an "
      f"event {response.duration_s:.1f} s long, {response.snr:.0f} times the noise.")
fig = plot_recording(rec, events, title="Mimosa pudica, one tap (dashed line)")
fig.savefig(out / "mimosa.png", dpi=140)

# --- Drosera (sundew), leaf touched with a flame, two electrodes ----------------------
rec = ps.load_sample("drosera_fire")
res = ps.propagation_velocity(rec, method="xcorr")
print(f"\nSundew slow wave: second electrode lags by {res['lag_s']:.2f} s over "
      f"{res['distance_mm']} mm, so it travels at {res['velocity_mm_s']:.1f} mm/s "
      f"(waveform correlation {res['correlation']:.2f}).")
fig = plot_recording(rec, title="Drosera, flame stimulus: the same wave at two electrodes")
fig.savefig(out / "drosera.png", dpi=140)
