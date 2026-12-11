"""The Venus flytrap counts: why a raindrop does not close the trap but a fly does.

Run:  python examples/02_flytrap_counts.py
"""

import numpy as np

import phytospike as ps

rng = np.random.default_rng(1)
scenarios = {
    "one raindrop": [3.0],
    "two raindrops, 50 s apart": [3.0, 53.0],
    "a fly walking in": [3.0, 11.0],
    "a struggling fly": list(3.0 + np.cumsum(rng.uniform(2.0, 9.0, 8))),
}
for name, touches in scenarios.items():
    trap = ps.TrapCounter()
    fired = trap.run(touches)
    state = "closed" if trap.closed else "open"
    if trap.digesting:
        state += " and digesting"
    when = f" at {trap.closed_at_s:.0f} s" if trap.closed else ""
    print(f"{name:28s} {len(fired)} action potentials -> trap {state}{when}")

# The same touches as a simulated recording, analysed like real data.
touches = scenarios["a struggling fly"]
rec, truth = ps.simulate_recording(
    90, 200.0, events=[{"time": t} for t in touches], species="dionaea", noise_rms=0.05, seed=0
)
events = ps.detect_events(rec, species="dionaea")
trap = ps.TrapCounter()
trap.run(events.column("onset_s"))
print(f"\nFrom the recording alone: {len(events)} action potentials detected, trap "
      f"{'closed' if trap.closed else 'open'} at {trap.closed_at_s:.1f} s, "
      f"amplitude spread {ps.amplitude_stereotypy(events):.2f} (all-or-none).")
