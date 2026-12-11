"""How to tell an action potential from a variation potential: propagate it.

An action potential keeps its size and speed. A variation potential (the wound signal)
shrinks and slows with distance. Run:  python examples/04_action_potential_vs_variation_potential.py
"""

import numpy as np

import phytospike as ps

# Action potential on an excitable cable, three electrodes 60 mm apart.
cable = ps.FitzHughNagumoCable(length_mm=400, velocity_mm_s=30, half_width_s=2.0)
t, v = cable.stimulate(1.0, position_mm=0.0).run(16.0, electrodes_mm=(150, 210, 270), fs=200)
rec = ps.Recording(v + np.random.default_rng(0).normal(0, 0.01, v.shape), 200.0,
                   positions_mm=[150, 210, 270])
print("action potential")
for a, b in ((0, 1), (1, 2)):
    r = ps.propagation_velocity(rec, ch_a=a, ch_b=b, method="xcorr")
    print(f"  electrodes {a}->{b}: {r['velocity_mm_s']:5.1f} mm/s, amplitude ratio "
          f"{r['amplitude_ratio']:.2f}")

# Variation potential after wounding, electrodes 15, 45 and 75 mm from the wound.
rec, _ = ps.simulate_recording(
    900, 20.0, events=[{"time": 30.0, "kind": "vp", "distance_mm": 15.0}], n_channels=3,
    spacing_mm=30.0, noise_rms=0.003, drift_rms=0.0, seed=0,
)
print("variation potential")
for a, b in ((0, 1), (1, 2)):
    r = ps.propagation_velocity(rec, ch_a=a, ch_b=b, smooth_hz=None)
    print(f"  electrodes {a}->{b}: {r['velocity_mm_s']:5.2f} mm/s, amplitude ratio "
          f"{r['amplitude_ratio']:.2f}")
