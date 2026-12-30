# Piano Hand-Vibrato MIDI Controller

Reads your hand movement via webcam (MediaPipe) and injects/modifies MIDI CC
messages (vibrato, mod wheel) on top of the raw MIDI passing through from
your piano to your DAW.

## One-time setup (Mac)

1. **Install dependencies** (in your conda env, which already has
   mediapipe/opencv/numpy/mido/rtmidi):

   ```bash
   pip install PySide6 pyqtgraph scipy
   ```

2. **Download the MediaPipe hand landmark model** and place it next to
   `capture.py`:

   ```bash
   cd piano_vibrato
   curl -L -o hand_landmarker.task \
     https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
   ```

3. **Enable the IAC Driver** (macOS's built-in virtual MIDI port):
   - Open **Audio MIDI Setup** (Spotlight search)
   - Window menu → **Show MIDI Studio**
   - Double-click **IAC Driver**
   - Check **"Device is online"**
   - Confirm a port named "Bus 1" exists (default) — this is what the app
     writes MIDI to, and what your DAW will see as a MIDI input.

4. In your DAW (Ableton/Logic), set the track's MIDI input to
   **IAC Driver (Bus 1)** instead of your KeyStep directly, since the app
   is now the thing forwarding + modifying your piano's MIDI.

## Running

```bash
python main.py
```

- Click **Start**. The camera preview should show your hand with green
  landmark dots once it locks on.
- Play the piano — notes should pass through to your DAW as normal.
- Move your hand as if adding vibrato (a small back-and-forth wobble,
  ~4-8 times/second) in front of the camera. Watch the yellow "Vibrato CC"
  line in the live plot respond.
- Tune the **Vibrato** tab sliders:
  - **Band low/high (Hz)**: the frequency range considered "vibrato".
    Widen this if your natural wobble rate varies; narrow it to reject
    incidental hand motion.
  - **Gain**: turn up if the CC value never reaches a useful range; turn
    down if it pins at 127 too easily.
  - **Gate**: raise this if a still hand still shows nonzero output
    (removes low-level jitter/noise).
  - **Attack/Release (ms)**: how fast the CC value rises/falls. Lower =
    snappier but can flicker; higher = smoother but laggier.
  - **Source**: `wrist_angle` (rotational wobble of the wrist) is a good
    default for a natural vibrato gesture; try `wrist_y` if you vibrato by
    bouncing vertically instead.
- The **Mod Wheel** tab maps static hand *position* (not motion) to CC1 —
  e.g. raising your hand higher increases the mod wheel value. It's
  disabled by default; enable it once vibrato feels good, and use the
  **Calibrate** button to set the current hand height as the "minimum"
  position.

## Architecture

```
capture.py         Camera + MediaPipe hand landmark detection (its own thread)
motion_analysis.py Signal processing: vibrato band-pass/envelope, mod-wheel mapping
midi_io.py          MIDI passthrough (piano -> IAC) + CC injection
config.py           Shared tunable parameters (dataclasses), GUI writes, analysis reads
gui.py               PySide6 window: sliders, live plots, camera preview, start/stop
main.py              Entry point
```

## Known limitations / next steps

- Uses the **first detected hand** each frame. If you want the app to
  ignore whichever hand is actively playing and only respond to the other
  hand's gesture, that needs `handedness`-based selection — flag it and
  we can add it.
- Latency is bounded by camera FPS (usually ~30fps => ~33ms floor) plus
  the ~1 second buffer the vibrato detector needs to see a full cycle
  before it can confidently report amplitude. This is inherent to
  detecting periodic motion at 3-8 Hz — a 3.5 Hz signal needs ~285ms
  just to see once cycle. If this feels too laggy in practice, consider
  a higher-framerate camera and/or a shorter buffer with a slightly
  wider frequency band as a tradeoff.
- MPE (per-finger pitch bend) is a substantially harder follow-on project
  — see the discussion in chat. Not implemented here.

## Vibrato output: pitch bend (default) or CC

On the Vibrato tab, **Output** selects how vibrato is sent:

- **Pitch bend**: a real oscillating pitch bend (about 100 messages/s) whose depth
  follows how strongly you wobble your hand and whose speed follows how fast you
  wobble. Needs no mapping in the synth beyond its normal pitch-wheel routing.
  Set **Synth bend range** to the synth's pitch-bend range (Wavetable default: 2
  semitones) so that **Depth (cents)** comes out right.
- **CC**: one CC value following wobble strength (needs mapping in the synth).

Hand position still goes out as the mod wheel (CC1) on the Mod Wheel tab.
New file: `vibrato_pitchbend.py`.
