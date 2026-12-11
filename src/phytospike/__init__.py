"""phytospike: electrophysiology toolkit for plants."""

from . import (
    benchmark,
    datasets,
    evoked,
    features,
    models,
    preprocess,
    realtime,
    simulate,
    species,
)
from .datasets import load_sample
from .detect import Event, EventTable, amplitude_stereotypy, classify_events, detect_events
from .features import electrome_features, windowed_features
from .io import read, read_byb, read_csv, read_wav, write_csv, write_wav
from .models import FitzHughNagumoCable, TrapCounter, ap_waveform, variation_potential
from .propagation import estimate_lag, propagation_velocity
from .realtime import OnlineDetector, OnlineEvent, replay
from .recording import Marker, Recording
from .simulate import colored_noise, simulate_recording

__version__ = "0.1.0"

__all__ = [
    "Event",
    "EventTable",
    "FitzHughNagumoCable",
    "Marker",
    "OnlineDetector",
    "OnlineEvent",
    "Recording",
    "TrapCounter",
    "amplitude_stereotypy",
    "ap_waveform",
    "benchmark",
    "classify_events",
    "colored_noise",
    "datasets",
    "detect_events",
    "electrome_features",
    "estimate_lag",
    "evoked",
    "features",
    "load_sample",
    "models",
    "preprocess",
    "propagation_velocity",
    "read",
    "read_byb",
    "read_csv",
    "read_wav",
    "realtime",
    "replay",
    "simulate",
    "simulate_recording",
    "species",
    "variation_potential",
    "windowed_features",
    "write_csv",
    "write_wav",
]
