"""
Shared, thread-safe configuration object.

The GUI thread writes to this; the analysis thread reads from it every frame.
Plain attribute assignment on simple types (float/int/bool/str) is atomic
enough under the GIL for this use case, so we don't need locks for reads/writes
of individual fields. We do NOT mutate compound structures in place.
"""
from dataclasses import dataclass, field


@dataclass
class VibratoConfig:
    # Which landmark drives the vibrato signal.
    # One of: "wrist_y", "wrist_x", "wrist_angle" (wrist->middle-MCP angle)
    source: str = "wrist_angle"

    # Band-pass filter range in Hz. Human hand vibrato is typically ~4-8 Hz.
    band_low: float = 3.5
    band_high: float = 8.0

    # Output gain: multiplies the filtered envelope before mapping to CC.
    gain: float = 1.0

    # Noise gate: envelope values below this (0-1 normalized) are treated as zero.
    gate: float = 0.05

    # Attack/release smoothing time constants in milliseconds, applied to the
    # final CC value to avoid audible/visible jitter.
    attack_ms: float = 30.0
    release_ms: float = 150.0

    # MIDI CC number used for vibrato output.
    cc_number: int = 1  # Mod wheel by default; user may want e.g. CC11 (expression)

    # Output MIDI channel (0-15 internally, shown as 1-16 in GUI)
    channel: int = 0

    enabled: bool = True

    # How vibrato is sent to the synth:
    #   "pitchbend": a real oscillating pitch-bend (works with any synth)
    #   "cc":        one CC value that follows how strongly the hand wobbles
    output: str = "pitchbend"
    depth_cents: float = 30.0          # peak pitch deviation at full wobble
    rate_hz: float = 5.5               # LFO rate when follow_rate is off
    follow_rate: bool = True           # use the wobble frequency measured from the hand
    bend_range_semitones: float = 2.0  # must match the synth's pitch-bend range


@dataclass
class ModWheelConfig:
    # Static hand-position -> mod wheel mapping (separate from vibrato).
    # e.g. vertical hand height controls CC1 baseline, vibrato adds on top.
    source: str = "wrist_y"

    # Input range (normalized 0-1 image coordinates) mapped to output 0-127.
    input_min: float = 0.3
    input_max: float = 0.9
    invert: bool = False

    cc_number: int = 1
    channel: int = 0

    smoothing_ms: float = 80.0

    enabled: bool = False  # off by default; vibrato-only is the first milestone


@dataclass
class AppConfig:
    midi_input_name: str = "Arturia KeyStep 37"
    midi_output_name: str = "IAC Driver Bus 1"
    camera_index: int = 0
    camera_fps_target: int = 30

    vibrato: VibratoConfig = field(default_factory=VibratoConfig)
    modwheel: ModWheelConfig = field(default_factory=ModWheelConfig)

    # If True, hand must be the *right* hand to control the mapping
    # (useful since pianists often only vibrato-gesture with one hand off-key,
    # or want the camera to ignore the hand that's currently playing).
    tracked_hand: str = "any"  # "any" | "left" | "right"
