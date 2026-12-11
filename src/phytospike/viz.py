"""Plotting helpers (need matplotlib: ``pip install phytospike[plot]``)."""

from __future__ import annotations

import numpy as np

from .detect import EventTable
from .recording import Recording

__all__ = ["plot_recording"]

_COLORS = {
    "ap_like": "#d1495b",
    "slow_wave": "#2e86ab",
    "artifact": "#9a9a9a",
    "unclassified": "#e9a23b",
}


def plot_recording(
    rec: Recording,
    events: EventTable | None = None,
    *,
    title: str | None = None,
    max_points: int = 20000,
    axes=None,
):
    """Plot each channel with stimulus markers and detected events shaded by label.

    Returns the matplotlib figure. Long recordings are thinned to ``max_points`` per channel
    for drawing only.
    """
    import matplotlib.pyplot as plt

    n = rec.n_channels
    if axes is None:
        fig, axes = plt.subplots(n, 1, figsize=(11, 2.4 * n + 0.6), sharex=True, squeeze=False)
        axes = axes[:, 0]
    else:
        axes = np.atleast_1d(axes)
        fig = axes[0].figure
    step = max(1, rec.n_samples // max_points)
    t = rec.times[::step]
    for ch, ax in enumerate(axes):
        ax.plot(t, rec.data[ch, ::step], color="#2f2f2f", lw=0.8)
        for m in rec.markers:
            ax.axvline(m.time, color="#3a7d44", lw=1.0, ls="--", alpha=0.8)
        seen = set()
        for e in events or ():
            if e.channel != ch:
                continue
            color = _COLORS.get(e.label, _COLORS["unclassified"])
            ax.axvspan(
                e.onset_s, e.offset_s, color=color, alpha=0.22, lw=0,
                label=e.label if e.label not in seen else None,
            )
            seen.add(e.label)
        ax.set_ylabel(f"{rec.ch_names[ch]} ({rec.units})")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if seen:
            ax.legend(loc="upper right", frameon=False, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    if title:
        axes[0].set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    return fig
