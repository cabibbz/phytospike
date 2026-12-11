"""Scoring detectors against simulated ground truth."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .detect import EventTable

__all__ = ["match_events", "score_detection"]


def match_events(
    events: EventTable, truth: Sequence[dict], tolerance_s: float = 2.0
) -> list[tuple[int, int]]:
    """Pair detections with true events of the same channel, nearest onset first.

    Returns ``(event_index, truth_index)`` pairs; each event and each truth is used once.
    """
    pairs = []
    for i, e in enumerate(events):
        for j, tr in enumerate(truth):
            if tr["channel"] == e.channel:
                d = abs(e.onset_s - tr["onset_s"])
                if d <= tolerance_s:
                    pairs.append((d, i, j))
    pairs.sort()
    used_e, used_t, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_e and j not in used_t:
            used_e.add(i)
            used_t.add(j)
            out.append((i, j))
    return out


def score_detection(
    events: EventTable, truth: Sequence[dict], tolerance_s: float = 2.0
) -> dict:
    """Precision, recall, F1 and timing/amplitude errors of a detection result."""
    pairs = match_events(events, truth, tolerance_s)
    tp = len(pairs)
    fp, fn = len(events) - tp, len(truth) - tp
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    onset_err = [events[i].onset_s - truth[j]["onset_s"] for i, j in pairs]
    amp_err = [
        abs(events[i].amplitude) / abs(truth[j]["amplitude"]) - 1.0
        for i, j in pairs
        if truth[j]["amplitude"] != 0
    ]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "onset_error_s": float(np.median(onset_err)) if onset_err else float("nan"),
        "onset_abs_error_s": float(np.median(np.abs(onset_err))) if onset_err else float("nan"),
        "amplitude_rel_error": float(np.median(amp_err)) if amp_err else float("nan"),
    }
