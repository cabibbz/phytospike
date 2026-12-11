"""Species profiles: typical time scales and velocities of plant electrical signals.

These numbers set simulation defaults and classification limits. They are rounded values
from reviews and classic papers, they vary with temperature, tissue, electrode placement and
recording method, and they are no substitute for measuring your own plant. Override anything
with :func:`dataclasses.replace`.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["SpeciesProfile", "PROFILES", "get"]


@dataclass(frozen=True)
class SpeciesProfile:
    name: str
    common_name: str
    ap_rise_s: float  # rise time constant of the simulated action potential
    ap_decay_s: float  # decay time constant of the simulated action potential
    ap_half_width_s: tuple[float, float]  # plausible range, used to label events as AP
    ap_velocity_mm_s: tuple[float, float]  # reported range of conduction velocity
    detect_window_s: float = 30.0  # baseline window that suits this species' events
    detect_smooth_hz: float = 10.0  # low-pass before detection
    notes: str = ""
    references: tuple[str, ...] = ()

    @property
    def typical_velocity_mm_s(self) -> float:
        lo, hi = self.ap_velocity_mm_s
        return (lo * hi) ** 0.5

    def classify_kwargs(self) -> dict:
        """Keyword arguments for :func:`phytospike.classify_events`."""
        return {"ap_half_width_s": self.ap_half_width_s}

    def detect_kwargs(self) -> dict:
        """Keyword arguments for :func:`phytospike.detect_events`."""
        return {"baseline_window_s": self.detect_window_s, "smooth_hz": self.detect_smooth_hz}


_REVIEW = "Fromm & Lautner (2007) Plant Cell Environ 30:249"
_SIBAOKA = "Sibaoka (1969) Annu Rev Plant Physiol 20:165"

PROFILES: dict[str, SpeciesProfile] = {
    "dionaea": SpeciesProfile(
        name="Dionaea muscipula",
        common_name="Venus flytrap",
        ap_rise_s=0.08,
        ap_decay_s=0.45,
        ap_half_width_s=(0.15, 3.0),
        ap_velocity_mm_s=(60.0, 200.0),
        detect_window_s=10.0,
        detect_smooth_hz=10.0,
        notes=(
            "Fastest well-studied plant action potential, about a second long. Each touch of "
            "a trigger hair fires one; two within roughly 30 s close the trap."
        ),
        references=(
            _SIBAOKA,
            "Hedrich & Neher (2018) Trends Plant Sci 23:220",
            "Boehm et al. (2016) Curr Biol 26:286",
        ),
    ),
    "mimosa": SpeciesProfile(
        name="Mimosa pudica",
        common_name="sensitive plant",
        ap_rise_s=0.25,
        ap_decay_s=1.6,
        ap_half_width_s=(0.5, 12.0),
        ap_velocity_mm_s=(20.0, 50.0),
        detect_window_s=30.0,
        detect_smooth_hz=5.0,
        notes="Touch-evoked action potential in the petiole precedes leaflet folding.",
        references=(_SIBAOKA, _REVIEW),
    ),
    "generic": SpeciesProfile(
        name="higher plant (generic)",
        common_name="generic",
        ap_rise_s=1.5,
        ap_decay_s=8.0,
        ap_half_width_s=(2.0, 60.0),
        ap_velocity_mm_s=(1.0, 50.0),
        detect_window_s=150.0,
        detect_smooth_hz=1.0,
        notes=(
            "Action potentials of non-specialised plants (tomato, maize, sunflower, willow) "
            "last seconds to tens of seconds and travel through the phloem."
        ),
        references=(_REVIEW,),
    ),
}

_ALIASES = {
    "venus flytrap": "dionaea",
    "flytrap": "dionaea",
    "dionaea muscipula": "dionaea",
    "mimosa pudica": "mimosa",
    "sensitive plant": "mimosa",
    "higher plant": "generic",
    "default": "generic",
}

#: Variation potentials (slow wave potentials) are not all-or-none; they follow wounding or
#: burning, last minutes, and slow down and shrink with distance. Typical apparent velocity.
VARIATION_POTENTIAL_VELOCITY_MM_S = (0.2, 5.0)
VARIATION_POTENTIAL_REFERENCES = (
    "Vodeneev, Akinchits & Sukhov (2015) Plant Signal Behav 10:e1057365",
    "Mousavi et al. (2013) Nature 500:422",
    "Zimmermann et al. (2009) Plant Physiol 149:1593",
)


def get(name: str | SpeciesProfile) -> SpeciesProfile:
    """Look up a profile by key, Latin name or common name (case-insensitive)."""
    if isinstance(name, SpeciesProfile):
        return name
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in PROFILES:
        raise KeyError(f"unknown species {name!r}; known: {sorted(PROFILES)}")
    return PROFILES[key]
