"""
Turns a stream of hand landmarks into two control signals:

1. VibratoDetector: isolates a periodic oscillation (~3-8 Hz) in a chosen
   scalar derived from the hand (e.g. wrist y, or wrist->middle-MCP angle),
   band-pass filters it, takes an envelope, and maps the envelope amplitude
   to a smoothed 0-127 CC value.

2. ModWheelMapper: a much simpler static mapping from a scalar hand
   position to a smoothed 0-127 CC value (e.g. hand height -> mod wheel).

Both operate on a rolling buffer sampled at whatever rate the camera
delivers frames (typically 30 Hz) -- NOT on individual MIDI events. The GUI
timer or the vision callback drives their `update()` calls.
"""
import math
import time
from collections import deque

import numpy as np
from scipy.signal import butter, sosfiltfilt

from capture import HandFrame, WRIST, MIDDLE_MCP


# Landmark groups that can be averaged into one position.
# MediaPipe indices: 0 wrist; 4/8/12/16/20 fingertips; 5/9/13/17 finger MCP knuckles.
LANDMARK_GROUPS = {
    "wrist": [0],
    "fingertips": [4, 8, 12, 16, 20],
    "fingertips_no_thumb": [8, 12, 16, 20],
    "knuckles": [5, 9, 13, 17],          # base of the fingers: stable, ignores finger curl
    "palm": [0, 5, 9, 13, 17],           # wrist + knuckles: the rigid part of the hand
    "all": list(range(21)),
}

# Every position source is "<group>_<axis>", e.g. "fingertips_y", "palm_x".
POSITION_SOURCES = [f"{g}_{a}" for g in LANDMARK_GROUPS for a in ("y", "x")]
ALL_SOURCES = ["wrist_angle"] + POSITION_SOURCES


def _group_mean(lm, group: str, axis: int) -> float:
    idx = LANDMARK_GROUPS[group]
    return sum(lm[i][axis] for i in idx) / len(idx)


def extract_scalar(frame: HandFrame, source: str):
    """Reduce a HandFrame's landmarks to a single float per `source` mode."""
    if frame.landmarks is None:
        return None
    lm = frame.landmarks
    if source == "wrist_angle":
        wx, wy, _ = lm[WRIST]
        mx, my, _ = lm[MIDDLE_MCP]
        return math.atan2(my - wy, mx - wx)
    # position sources: "<group>_<x|y>"
    group, _, axis_name = source.rpartition("_")
    if group in LANDMARK_GROUPS and axis_name in ("x", "y"):
        return _group_mean(lm, group, 0 if axis_name == "x" else 1)
    raise ValueError(f"Unknown source: {source}")


class _EnvelopeSmoother:
    """Simple one-pole attack/release smoother for a non-negative signal."""

    def __init__(self, attack_ms: float, release_ms: float, sample_rate_hz: float):
        self.attack_ms = attack_ms
        self.release_ms = release_ms
        self.sample_rate_hz = sample_rate_hz
        self._value = 0.0

    def _coef(self, ms: float) -> float:
        if ms <= 0:
            return 0.0
        tau = ms / 1000.0
        return math.exp(-1.0 / (tau * self.sample_rate_hz))

    def process(self, target: float) -> float:
        coef = self._coef(self.attack_ms if target > self._value else self.release_ms)
        self._value = coef * self._value + (1 - coef) * target
        return self._value


class VibratoDetector:
    def __init__(self, config, sample_rate_hz: float = 30.0):
        self.config = config  # a VibratoConfig instance; read fresh each update()
        self.sample_rate_hz = sample_rate_hz

        # ~1 second buffer is enough for a 3.5 Hz filter to settle usefully,
        # and small enough to keep latency low.
        self.buffer_len = max(16, int(sample_rate_hz * 1.0))
        self._buffer = deque(maxlen=self.buffer_len)
        self._smoother = _EnvelopeSmoother(
            config.attack_ms, config.release_ms, sample_rate_hz
        )
        self._baseline = None  # slow running average, subtracted to remove drift

        # Dominant wobble frequency measured from the hand (Hz), smoothed.
        self.estimated_freq = 5.5
        self._last_ts = None

    def reset(self):
        self._buffer.clear()
        self._baseline = None

    def update(self, frame: HandFrame) -> int:
        """Call once per camera frame. Returns the current CC value (0-127)."""
        cfg = self.config
        value = extract_scalar(frame, cfg.source)

        # Track the real camera frame rate: the filter and the frequency
        # estimate are only correct if they know the true sample rate.
        if self._last_ts is not None:
            dt = frame.timestamp - self._last_ts
            if 0.005 < dt < 0.5:
                self.sample_rate_hz = 0.95 * self.sample_rate_hz + 0.05 * (1.0 / dt)
                self._smoother.sample_rate_hz = self.sample_rate_hz
        self._last_ts = frame.timestamp

        if value is None:
            # No hand detected this frame -- decay toward zero rather than
            # freezing or snapping, so a brief occlusion doesn't glitch.
            self._smoother.attack_ms = cfg.attack_ms
            self._smoother.release_ms = cfg.release_ms
            cc = self._smoother.process(0.0)
            return int(round(cc * 127))

        self._buffer.append(value)

        # Running baseline (slow EMA) removes hand drift / repositioning so
        # the band-pass filter only has to deal with the oscillation itself.
        alpha = 0.05
        self._baseline = value if self._baseline is None else (
            alpha * value + (1 - alpha) * self._baseline
        )
        centered = value - self._baseline

        arr = None
        if len(self._buffer) < self.buffer_len:
            envelope = 0.0
        else:
            arr = np.array(self._buffer) - self._baseline
            envelope = self._bandpass_envelope(arr, cfg.band_low, cfg.band_high)

        envelope *= cfg.gain
        if envelope < cfg.gate:
            envelope = 0.0
        elif arr is not None:
            # Real wobble present: refine the frequency estimate.
            f = self._estimate_freq(arr, cfg.band_low, cfg.band_high)
            if f is not None:
                self.estimated_freq = 0.85 * self.estimated_freq + 0.15 * f
        envelope = min(envelope, 1.0)

        self._smoother.attack_ms = cfg.attack_ms
        self._smoother.release_ms = cfg.release_ms
        smoothed = self._smoother.process(envelope)
        return int(round(smoothed * 127))

    def _estimate_freq(self, arr: np.ndarray, low: float, high: float):
        """Dominant frequency (Hz) inside [low, high] via a zero-padded FFT."""
        x = (arr - arr.mean()) * np.hanning(len(arr))
        nfft = 512
        spec = np.abs(np.fft.rfft(x, nfft))
        freqs = np.fft.rfftfreq(nfft, 1.0 / self.sample_rate_hz)
        mask = (freqs >= low) & (freqs <= high)
        if not mask.any() or spec[mask].max() <= 0:
            return None
        return float(freqs[mask][np.argmax(spec[mask])])

    def _bandpass_envelope(self, arr: np.ndarray, low: float, high: float) -> float:
        nyq = self.sample_rate_hz / 2.0
        low_n = max(0.01, low / nyq)
        high_n = min(0.99, high / nyq)
        if low_n >= high_n:
            return 0.0
        sos = butter(2, [low_n, high_n], btype="band", output="sos")
        filtered = sosfiltfilt(sos, arr)
        # RMS of the last portion of the filtered window as the envelope,
        # normalized by an empirical scale factor (tune via the gain slider
        # in the GUI rather than hardcoding a "true" amplitude-to-CC ratio).
        recent = filtered[-int(self.sample_rate_hz * 0.3):]
        rms = float(np.sqrt(np.mean(recent ** 2))) if len(recent) else 0.0
        return rms * 20.0  # empirical scale so gain=1.0 gives a usable range


class ModWheelMapper:
    def __init__(self, config, sample_rate_hz: float = 30.0):
        self.config = config  # ModWheelConfig
        self.sample_rate_hz = sample_rate_hz
        self._smoother = _EnvelopeSmoother(
            config.smoothing_ms, config.smoothing_ms, sample_rate_hz
        )

    def update(self, frame: HandFrame) -> int:
        cfg = self.config
        value = extract_scalar(frame, cfg.source)
        if value is None:
            smoothed = self._smoother.process(self._smoother._value)
            return int(round(smoothed * 127))

        lo, hi = cfg.input_min, cfg.input_max
        norm = 0.0 if hi == lo else (value - lo) / (hi - lo)
        norm = max(0.0, min(1.0, norm))
        if cfg.invert:
            norm = 1.0 - norm

        self._smoother.attack_ms = cfg.smoothing_ms
        self._smoother.release_ms = cfg.smoothing_ms
        smoothed = self._smoother.process(norm)
        return int(round(smoothed * 127))
