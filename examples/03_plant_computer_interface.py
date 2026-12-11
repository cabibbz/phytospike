"""A plant as an input device: react to an action potential while it is still rising.

Replays the bundled Mimosa recording through the streaming detector. Swap ``replay`` for
``ps.realtime.SerialSource("COM5")`` (or "/dev/ttyUSB0") to run it on a live plant with the
Arduino sketch in hardware/arduino_stream.

Run:  python examples/03_plant_computer_interface.py
"""

import phytospike as ps

rec = ps.load_sample("mimosa_tap").pick(0)
tap = rec.marker_times()[0]
clock = [0.0]


def on_onset(time_s: float, polarity: int) -> None:
    print(f"[{clock[0]:6.2f} s] plant signal detected (began at {time_s:.2f} s, "
          f"{'up' if polarity > 0 else 'down'}) -> do something: switch a lamp, send a message")


def on_event(event: ps.OnlineEvent) -> None:
    print(f"[{clock[0]:6.2f} s] event over: {event.duration_s:.1f} s long, "
          f"amplitude {event.amplitude:.0f} counts")


detector = ps.OnlineDetector(rec.fs, on_onset=on_onset, on_event=on_event)
print(f"The leaf is tapped at {tap:.2f} s.")
for chunk in ps.replay(rec, chunk_s=0.05):
    clock[0] += len(chunk) / rec.fs
    detector.process(chunk)
