"""
Turns the detected hand wobble into a real, oscillating pitch bend.

A small thread runs at ~100 Hz and sends pitch-bend messages:

    bend = depth * sin(phase)

where
  - depth  = (wobble strength 0..1 from VibratoDetector) * depth_cents
  - rate   = the wobble frequency measured from the hand (or a fixed rate)

Why an LFO instead of forwarding the raw hand motion? The camera delivers
~30 samples/s, which would make the pitch bend steppy. The LFO is smooth and
only borrows strength and speed from the hand.
"""
import math
import threading
import time


class VibratoPitchBend(threading.Thread):
    def __init__(self, engine, config, update_hz: float = 100.0):
        super().__init__(daemon=True)
        self.engine = engine
        self.config = config  # VibratoConfig, read live
        self.interval = 1.0 / update_hz

        self.envelope = 0.0                    # 0..1, written by the camera thread
        self.detected_hz = config.rate_hz      # written by the camera thread

        self._halt = threading.Event()
        self._phase = 0.0
        self._last_value = None
        self._last_channel = config.channel

    def set_input(self, envelope: float, detected_hz: float):
        self.envelope = max(0.0, min(1.0, envelope))
        self.detected_hz = detected_hz

    def run(self):
        last = time.perf_counter()
        next_tick = last
        while not self._halt.is_set():
            now = time.perf_counter()
            dt = now - last
            last = now
            cfg = self.config

            active = cfg.enabled and cfg.output == "pitchbend"
            env = self.envelope if active else 0.0
            rate = self.detected_hz if cfg.follow_rate else cfg.rate_hz
            rate = max(0.5, min(15.0, rate))

            self._phase = (self._phase + 2.0 * math.pi * rate * dt) % (2.0 * math.pi)
            semitones = env * (cfg.depth_cents / 100.0) * math.sin(self._phase)
            value = int(round(semitones / max(cfg.bend_range_semitones, 0.1) * 8192))
            value = max(-8192, min(8191, value))

            # If the output channel was changed in the GUI, re-center the old one.
            if cfg.channel != self._last_channel:
                self.engine.send_pitchbend(self._last_channel, 0)
                self._last_channel = cfg.channel
                self._last_value = None

            # Only send on change: silent while the hand is still.
            if value != self._last_value:
                self.engine.send_pitchbend(cfg.channel, value)
                self._last_value = value

            next_tick += self.interval
            delay = next_tick - time.perf_counter()
            if delay > 0:
                self._halt.wait(delay)
            else:
                next_tick = time.perf_counter()

    def stop(self):
        self._halt.set()
        self.join(timeout=1.0)
        # Leave the pitch wheel centred.
        try:
            self.engine.send_pitchbend(self.config.channel, 0)
        except Exception:
            pass
