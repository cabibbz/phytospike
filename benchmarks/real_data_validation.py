"""Do detected events follow the stimulus markers in real recordings?

Run:  python benchmarks/real_data_validation.py [FOLDER]

FOLDER is where the public plant library (Madariaga et al. 2024) is, or where it will be
downloaded (about 80 MB). The script counts the onsets of detected, non-artifact events in
three periods of each recording and reports the rate in each:

    before   from the start to the first marker
    during   from the first marker to the next marker with a different label, or for
             files with one kind of marker the 6 s after it
    after    from the end of "during" to the end of the file

The library does not document what its marker labels mean. In most genera a marker "1" is
followed about five seconds later by a marker "2", which reads as stimulus on and stimulus
off, and that is the assumption here. If the detector reported noise, the three rates would
be equal. An event during a stimulus can still be the electrode moving, not the plant: the
recordings cannot tell those apart, and neither can this script.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

import phytospike as ps

SINGLE_MARKER_WINDOW_S = 6.0
PRESETS = {"Mimosa": "mimosa", "Dionaea": "dionaea"}


def analyse(path: Path, species: str | None):
    rec = ps.read_byb(path)
    if not rec.markers or rec.duration < 12.0:
        return None
    rec = rec.trim_edges(0.5).resample(100).pick(0)
    if not rec.markers:
        return None
    first = rec.markers[0]
    other = [m.time for m in rec.markers if m.label != first.label and m.time > first.time]
    end = min(other) if other else first.time + SINGLE_MARKER_WINDOW_S
    end = min(end, first.time + 15.0, rec.duration)
    events = ps.classify_events(ps.detect_events(rec, species=species), species=species)
    onsets = np.array([e.onset_s for e in events if e.label != "artifact"])
    periods = ((0.0, first.time), (first.time, end), (end, rec.duration))
    return [(int(np.sum((onsets >= a) & (onsets < b))), b - a) for a, b in periods]


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("plant_library")
    root = folder if (folder / "Mimosa").exists() else ps.datasets.fetch_plant_library(folder)
    warnings.simplefilter("ignore")
    print(f"{'genus':15s} {'files':>5s} | events per minute: {'before':>7s} {'during':>7s} "
          f"{'after':>7s} | during / rest")
    total = np.zeros((3, 2))
    for genus_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        acc, files = np.zeros((3, 2)), 0
        for wav in sorted(genus_dir.rglob("*.wav")):
            try:
                res = analyse(wav, PRESETS.get(genus_dir.name))
            except ValueError:
                res = None
            if res is None:
                continue
            files += 1
            acc += np.array(res, dtype=float)
        total += acc
        if files >= 5:
            report(genus_dir.name, files, acc)
    report("all genera", 0, total)


def report(name: str, files: int, acc: np.ndarray) -> None:
    rate = 60.0 * acc[:, 0] / np.maximum(acc[:, 1], 1e-9)
    rest = 60.0 * (acc[0, 0] + acc[2, 0]) / max(acc[0, 1] + acc[2, 1], 1e-9)
    ratio = rate[1] / rest if rest > 0 else float("inf")
    print(f"{name:15s} {files if files else '':>5} | {'':18s} {rate[0]:7.1f} {rate[1]:7.1f} "
          f"{rate[2]:7.1f} | {ratio:6.1f}x   ({int(acc[1, 0])} events in {acc[1, 1]:.0f} s)")


if __name__ == "__main__":
    main()
