# phytospike

**Electrophysiology for plants.** Read a recording from a plant, find its electrical events, measure them, time them between two electrodes, and react to them live.

Plants signal electrically: a touched Mimosa leaf fires an action potential before it folds, a Venus flytrap counts two of them before it closes, and a wound sends a slow wave through the whole plant. Animal electrophysiology has MNE, NeuroKit and SpikeInterface. Plant recordings have had spreadsheet macros and one-off scripts. Plant signals are also thousands of times slower than neural ones, so the neural tools' filters and detectors do not fit them.

```bash
git clone https://github.com/cabibbz/phytospike && cd phytospike
pip install ".[plot]"
phytospike demo
```

```
A real Mimosa pudica recording: the leaf is tapped at 14.1 s (Madariaga et al. 2024, CC BY 4.0).

ch   onset_s    peak_s   dur_s        amp    snr  label
 0      0.25      1.12    2.65        414   15.6  ap_like
 1     15.22     15.44    0.31       2258   59.8  artifact (biphasic)
 0     15.23     15.74    3.03       6651  251.4  ap_like
 ...
The plant answered 1.11 s after the tap with an event 3.0 s long, 251 times the noise.
```

![A real Mimosa pudica recording with the detected response](https://raw.githubusercontent.com/cabibbz/phytospike/main/docs/img/mimosa.png)

## What it does

| | |
|---|---|
| **Read** | Backyard Brains SpikeRecorder files (`.wav` + `-events.txt`), any WAV, CSV from an Arduino or a data logger |
| **Detect** | `detect_events`: drift-proof baseline, robust noise estimate, onset, peak, amplitude, duration, rise time, half-width, area, signal-to-noise for every event |
| **Classify** | by time scale: `ap_like`, `slow_wave`, `artifact`, with presets for Venus flytrap and Mimosa |
| **Propagation** | `propagation_velocity`: lag, velocity, direction and amplitude change between two electrodes |
| **Features** | `electrome_features`: spectral slope, band powers, sample and approximate entropy, DFA, Hjorth parameters, for whole recordings or sliding windows |
| **Live** | `OnlineDetector`: sample-by-sample detection that reports an event while it is still rising, for plant-computer interfaces |
| **Models** | an excitable cable with a known conduction velocity, a variation-potential model, the flytrap's touch counter, and a recording simulator with ground truth |
| **Stimulus-locked** | epochs, response latency and response rate against chance |

## Five lines

```python
import phytospike as ps

rec = ps.read("my_plant.wav")                        # or .csv, or ps.load_sample("mimosa_tap")
events = ps.classify_events(ps.detect_events(rec, species="mimosa"), species="mimosa")
print(events.summary())
events.to_csv("events.csv")
```

Two electrodes a known distance apart give a conduction velocity:

```python
rec = ps.load_sample("drosera_fire")                 # sundew leaf, flame stimulus
ps.propagation_velocity(rec, method="xcorr")
# {'lag_s': 2.63, 'velocity_mm_s': 6.8, 'direction': 'a->b', 'correlation': 0.92, ...}
```

A plant as an input device:

```python
detector = ps.OnlineDetector(fs=100, on_onset=lambda t, polarity: lamp.toggle())
for chunk in ps.realtime.SerialSource("/dev/ttyUSB0"):   # see hardware/arduino_stream
    detector.process(chunk)
```

On the bundled Mimosa recording the live detector reports the action potential 0.13 s after it begins (`examples/03_plant_computer_interface.py`).

The command line does the same without Python:

```bash
phytospike detect recording.wav --species dionaea --csv events.csv --plot events.png
phytospike velocity recording.wav --distance-mm 20
phytospike features recording.csv --fs 10 --window 60
phytospike simulate test.wav --species mimosa --events 5
```

## How well does it work

### On simulated recordings, where the truth is known

`python benchmarks/detection_benchmark.py --seeds 30`: five action potentials per recording, pink noise, and slow electrode drift as large as the events themselves.

| Signal-to-noise | Venus flytrap preset | Mimosa preset | Generic preset |
|---|---|---|---|
| 20 | F1 0.98 | F1 0.98 | F1 0.96 |
| 10 | F1 0.98 | F1 0.99 | F1 0.97 |
| 5 | F1 0.98 | F1 0.99 | F1 0.98 |
| 3 | F1 0.75 | F1 0.75 | F1 0.75 |

Amplitudes are within 3 % at a signal-to-noise ratio of 10 and biased 7 to 8 % high at 5. On recordings with no events at all, the default threshold gives about one false event per hour (0.5 in white noise, 1.0 in pink and in Brownian noise). Below a ratio of 5 the default threshold misses events, by design. At very high ratios (50) the score drops to 0.87 to 0.96, because noise that small leaves the drift as the largest thing in the recording. Full table: `benchmarks/detection_results.txt`.

The excitable-cable model is calibrated so that its pulse travels at the velocity you ask for; the velocity estimators recover it to within 5 % in the test suite, and to within 2 % in `examples/04`.

### On real recordings

The public plant library of Madariaga et al. (2024) holds 361 recordings from 22 genera with stimulus markers. `python benchmarks/real_data_validation.py` runs the detector on every recording that has markers and counts event onsets before, during and after the marked stimulus:

| | before | during the stimulus | after |
|---|---|---|---|
| Detected events per minute, all genera | 6.1 | **13.2** | 2.9 |

Events are 3.7 times as frequent during the stimulus as outside it (371 events in 28 minutes of stimulus time; the ratio is between 2.2 and 6.6 in 15 of 17 genera). Per genus: `benchmarks/real_data_results.txt`.

What this does and does not show:

- The library does not document its marker labels. The numbers assume that the first marker is the start of the stimulus and the next different marker its end.
- An event during a stimulus can be the electrode moving rather than the plant. The recordings cannot tell the two apart, and neither can this package. The table shows that the detector responds to what happens in the recording, not that every event is a plant signal.
- The sundew velocities (2 to 7 mm/s in three recordings where two estimators agree) assume that the "Distance" in the file names is the electrode spacing.
- Nobody has hand-labelled these recordings, so there is no precision or recall on real data yet. Hand-labelled recordings are the contribution this project needs most.

## Things to know before you trust a number

- **Labels are descriptions, not physiology.** `ap_like` means "has the time scale of an action potential in this species". Telling an action potential from a variation potential needs propagation: an action potential keeps its amplitude and speed, a variation potential loses both with distance (`examples/04_action_potential_vs_variation_potential.py`).
- **Pick the preset or set the time scale.** A flytrap action potential lasts about a second, one in a tomato or a sunflower tens of seconds. `species="dionaea"`, `"mimosa"` or the slow `"generic"` set the smoothing and baseline windows; for anything else pass `baseline_window_s` (several times the event length) and `smooth_hz`. The species numbers are approximate ranges from the literature and are meant to be overridden.
- **Units are whatever your amplifier produced.** WAV files are in counts unless you pass `scale=`.
- **Extracellular amplitudes depend on the electrode contact.** Compare shapes, timing and counts across plants, not raw amplitudes.
- **Very clean recordings need a floor.** Above a signal-to-noise ratio of about 100, a threshold of five sigma is small enough to pick up baseline wiggles. Pass `min_amplitude=`.

## Recording from a plant

Any amplifier that outputs a voltage works. Two common routes:

- A Backyard Brains Plant SpikerBox, recorded with their SpikeRecorder app. `ps.read` opens its files with the markers.
- An instrumentation amplifier (for example an AD8232 or INA128 board) into an Arduino analog pin. `hardware/arduino_stream/arduino_stream.ino` streams the samples as text at 100 Hz; `ps.realtime.SerialSource` reads them (`pip install "phytospike[serial]"`).

Silver/silver-chloride electrodes with conductive gel, a reference electrode in the soil, and a grounded metal box around the plant remove most of the mains hum. `rec.notch(50)` removes the rest.

## Examples

| | |
|---|---|
| `examples/01_real_mimosa.py` | detect a real response to a tap; measure a real conduction velocity |
| `examples/02_flytrap_counts.py` | why one raindrop does not close a Venus flytrap and a fly does |
| `examples/03_plant_computer_interface.py` | react to an action potential while it is still rising |
| `examples/04_action_potential_vs_variation_potential.py` | tell the two apart by how they travel |

## Tests

```bash
pip install -e ".[dev]"
pytest          # 108 tests, about ten seconds
```

The tests check the numerics against known answers: spectral slope and DFA of coloured noise, sample entropy against a brute-force implementation, the cable's all-or-none response, refractory period and velocity, detection against analytic waveforms, the streaming detector against the offline one, and the real recordings.

## Data and citation

The three bundled recordings and the library that `ps.datasets.fetch_plant_library()` downloads are from:

> Madariaga D, Arro D, Irarrázaval C, Soto A, Guerra F, Romero A, Ovalle F, Fedrigolli E, DesRosiers T, Serbe-Kamp É, Marzullo T (2024). A library of electrophysiological responses in plants: a model of transversal education and open science. *Plant Signaling & Behavior* 19(1):2310977. doi:10.1080/15592324.2024.2310977. CC BY 4.0.

The download uses the packaged copy by Martínez Sánchez (2026), doi:10.5281/zenodo.20577639, CC BY 4.0. Details and the changes made to the bundled excerpts are in `src/phytospike/data/README.md`.

The flytrap counter follows Böhm et al. (2016), *Current Biology* 26:286, and Suda et al. (2020), *Nature Plants* 6:1219.

The code is MIT licensed. To cite the software, see `CITATION.cff`.

## Contributing

Most wanted: hand-labelled recordings (any species, any amplifier), readers for other loggers, and species presets backed by measurements. Open an issue with a recording and what you expected to see.
