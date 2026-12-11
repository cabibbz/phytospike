"""Detection accuracy on simulated recordings with known ground truth.

Run:  python benchmarks/detection_benchmark.py [--seeds 30]

For each species profile and signal-to-noise ratio, simulates recordings (4 minutes, or 15
for the slow generic profile) with five action potentials in pink noise plus slow drift as
large as the events, runs ``detect_events(rec, species=...)``, and scores it against the
truth. Also reports the false-alarm rate on recordings with no events.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np

import phytospike as ps
from phytospike.benchmark import score_detection

DURATION = {"dionaea": 240, "mimosa": 240, "generic": 900}


def run(species: str, noise: float, drift: float, seeds: int, beta: float = 1.0) -> dict:
    tot = {"tp": 0, "fp": 0, "fn": 0}
    amp, onset = [], []
    for seed in range(seeds):
        rec, truth = ps.simulate_recording(
            DURATION[species], 100, events=5, species=species, noise_rms=noise,
            noise_beta=beta, drift_rms=drift, seed=seed,
        )
        sc = score_detection(ps.detect_events(rec, species=species), truth)
        for k in tot:
            tot[k] += sc[k]
        amp.append(sc["amplitude_rel_error"])
        onset.append(sc["onset_abs_error_s"])
    p = tot["tp"] / max(tot["tp"] + tot["fp"], 1)
    r = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "amp_err": float(np.nanmedian(amp)), "onset_err": float(np.nanmedian(onset)),
        }


def false_alarms_per_hour(noise: float, drift: float, seeds: int, beta: float = 1.0) -> float:
    n = 0
    for seed in range(seeds):
        rec, _ = ps.simulate_recording(
            240, 100, events=0, noise_rms=noise, noise_beta=beta, drift_rms=drift, seed=seed
        )
        n += len(ps.detect_events(rec))
    return n / (seeds * 240 / 3600)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()
    print(f"{'species':8s} {'SNR':>4s} {'drift':>5s} | {'prec':>5s} {'recall':>6s} {'F1':>5s} "
          f"{'amp err':>8s} {'onset err':>9s}")
    for species in ("dionaea", "mimosa", "generic"):
        for noise, drift in ((0.02, 1.0), (0.05, 1.0), (0.1, 1.0), (0.2, 1.0), (0.33, 1.0)):
            r = run(species, noise, drift, args.seeds)
            print(f"{species:8s} {1 / noise:4.0f} {drift:5.1f} | {r['precision']:5.2f} "
                  f"{r['recall']:6.2f} {r['f1']:5.2f} {r['amp_err']:+8.1%} {r['onset_err']:8.2f}s")
    print()
    for beta, name in ((0.0, "white"), (1.0, "pink"), (2.0, "brown")):
        fa = false_alarms_per_hour(0.1, 1.0, args.seeds, beta)
        print(f"false alarms on event-free recordings, {name:5s} noise: {fa:5.1f} per hour")


if __name__ == "__main__":
    main()
