"""
Main application window. Wires together:
  - HandTracker (camera thread) -> feeds landmark frames
  - VibratoDetector / ModWheelMapper -> compute CC values from those frames
  - MidiEngine -> passthrough + CC injection
  - pyqtgraph live plots of vibrato/modwheel CC over time
  - Camera preview with landmark overlay

All camera/analysis work happens off the Qt main thread (in HandTracker's
thread); results are marshalled back via a Qt timer polling a small shared
state object, which is simpler and safer than cross-thread signal emission
for this use case.
"""
import sys
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QMainWindow, QPushButton, QSlider, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)
import pyqtgraph as pg

from config import AppConfig
from capture import HandTracker, HandFrame
from motion_analysis import VibratoDetector, ModWheelMapper, ALL_SOURCES
from midi_io import MidiEngine
from vibrato_pitchbend import VibratoPitchBend


def slider_row(label_text, minimum, maximum, initial, decimals=0, step=1):
    """Helper: builds (QLabel, QSlider) where the slider works in integer
    steps internally but represents float ranges via a scale factor."""
    scale = 10 ** decimals
    slider = QSlider(Qt.Horizontal)
    slider.setMinimum(int(minimum * scale))
    slider.setMaximum(int(maximum * scale))
    slider.setValue(int(initial * scale))
    slider.setSingleStep(int(step * scale))
    label = QLabel(f"{label_text}: {initial}")
    return label, slider, scale


class SharedState:
    """Written by the camera thread, read by the Qt timer. Simple attribute
    assignment is fine here without a lock (see config.py note)."""

    def __init__(self):
        self.latest_frame: HandFrame | None = None
        self.preview_bgr = None
        self.vibrato_cc = 0
        self.modwheel_cc = 0


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Piano Hand-Vibrato MIDI Controller")
        self.resize(1100, 700)

        self.app_config = AppConfig()
        self.state = SharedState()

        self.midi_engine = None
        self.tracker = None
        self.vibrato_lfo = None
        self.vibrato_detector = VibratoDetector(self.app_config.vibrato)
        self.modwheel_mapper = ModWheelMapper(self.app_config.modwheel)

        self._plot_buffer_len = 150
        self._vibrato_history = deque([0] * self._plot_buffer_len, maxlen=self._plot_buffer_len)
        self._modwheel_history = deque([0] * self._plot_buffer_len, maxlen=self._plot_buffer_len)

        self._build_ui()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)  # ~30 fps UI refresh
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start()

    # ---------------------------------------------------------- UI layout
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # Left: camera preview + start/stop
        left = QVBoxLayout()
        self.preview_label = QLabel("Camera preview")
        self.preview_label.setFixedSize(480, 360)
        self.preview_label.setStyleSheet("background-color: #222; color: white;")
        self.preview_label.setAlignment(Qt.AlignCenter)
        left.addWidget(self.preview_label)

        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._on_start_stop)
        left.addWidget(self.start_button)

        self.status_label = QLabel("Stopped")
        left.addWidget(self.status_label)

        left.addWidget(self._build_ports_group())
        left.addStretch()
        root.addLayout(left, stretch=0)

        # Right: tabs for vibrato / modwheel controls + live plots
        right = QVBoxLayout()
        self.plot_widget = pg.PlotWidget(title="Live CC output")
        self.plot_widget.setYRange(0, 127)
        self.plot_widget.addLegend()
        self.vibrato_curve = self.plot_widget.plot(
            list(self._vibrato_history), pen=pg.mkPen("y", width=2), name="Vibrato CC"
        )
        self.modwheel_curve = self.plot_widget.plot(
            list(self._modwheel_history), pen=pg.mkPen("c", width=2), name="Mod Wheel CC"
        )
        right.addWidget(self.plot_widget, stretch=1)

        tabs = QTabWidget()
        tabs.addTab(self._build_vibrato_tab(), "Vibrato")
        tabs.addTab(self._build_modwheel_tab(), "Mod Wheel")
        right.addWidget(tabs, stretch=0)

        root.addLayout(right, stretch=1)

    def _build_ports_group(self):
        box = QGroupBox("MIDI Ports")
        layout = QVBoxLayout(box)

        layout.addWidget(QLabel("Input (from piano):"))
        self.input_combo = QComboBox()
        self.input_combo.addItems(MidiEngine.list_ports()["inputs"])
        idx = self.input_combo.findText(self.app_config.midi_input_name)
        if idx >= 0:
            self.input_combo.setCurrentIndex(idx)
        layout.addWidget(self.input_combo)

        layout.addWidget(QLabel("Output (to DAW, e.g. IAC Driver):"))
        self.output_combo = QComboBox()
        self.output_combo.addItems(MidiEngine.list_ports()["outputs"])
        idx = self.output_combo.findText(self.app_config.midi_output_name)
        if idx >= 0:
            self.output_combo.setCurrentIndex(idx)
        layout.addWidget(self.output_combo)

        refresh_btn = QPushButton("Refresh ports")
        refresh_btn.clicked.connect(self._refresh_ports)
        layout.addWidget(refresh_btn)

        return box

    def _refresh_ports(self):
        ports = MidiEngine.list_ports()
        self.input_combo.clear()
        self.input_combo.addItems(ports["inputs"])
        self.output_combo.clear()
        self.output_combo.addItems(ports["outputs"])

    def _build_vibrato_tab(self):
        cfg = self.app_config.vibrato
        w = QWidget()
        grid = QGridLayout(w)
        row = 0

        self.vibrato_enabled_cb = QCheckBox("Enabled")
        self.vibrato_enabled_cb.setChecked(cfg.enabled)
        self.vibrato_enabled_cb.toggled.connect(lambda v: setattr(cfg, "enabled", v))
        grid.addWidget(self.vibrato_enabled_cb, row, 0, 1, 2); row += 1

        grid.addWidget(QLabel("Source:"), row, 0)
        source_combo = QComboBox()
        source_combo.addItems(ALL_SOURCES)
        source_combo.setCurrentText(cfg.source)
        source_combo.currentTextChanged.connect(lambda v: setattr(cfg, "source", v))
        grid.addWidget(source_combo, row, 1); row += 1

        row = self._add_slider(grid, row, "Band low (Hz)", 1.0, 10.0, cfg.band_low, 1,
                                 lambda v: setattr(cfg, "band_low", v))
        row = self._add_slider(grid, row, "Band high (Hz)", 2.0, 12.0, cfg.band_high, 1,
                                 lambda v: setattr(cfg, "band_high", v))
        row = self._add_slider(grid, row, "Gain", 0.1, 5.0, cfg.gain, 2,
                                 lambda v: setattr(cfg, "gain", v))
        row = self._add_slider(grid, row, "Gate", 0.0, 0.5, cfg.gate, 2,
                                 lambda v: setattr(cfg, "gate", v))
        row = self._add_slider(grid, row, "Attack (ms)", 1, 200, cfg.attack_ms, 0,
                                 lambda v: setattr(cfg, "attack_ms", v))
        row = self._add_slider(grid, row, "Release (ms)", 1, 500, cfg.release_ms, 0,
                                 lambda v: setattr(cfg, "release_ms", v))

        grid.addWidget(QLabel("Output:"), row, 0)
        out_combo = QComboBox()
        out_combo.addItems(["Pitch bend", "CC"])
        out_combo.setCurrentIndex(0 if cfg.output == "pitchbend" else 1)
        out_combo.currentIndexChanged.connect(
            lambda i: setattr(cfg, "output", "pitchbend" if i == 0 else "cc"))
        grid.addWidget(out_combo, row, 1); row += 1

        row = self._add_slider(grid, row, "Depth (cents)", 0, 200, cfg.depth_cents, 0,
                                 lambda v: setattr(cfg, "depth_cents", v))

        follow_cb = QCheckBox("Follow my wobble speed")
        follow_cb.setChecked(cfg.follow_rate)
        follow_cb.toggled.connect(lambda v: setattr(cfg, "follow_rate", v))
        grid.addWidget(follow_cb, row, 0, 1, 2); row += 1

        row = self._add_slider(grid, row, "Fixed rate (Hz)", 2.0, 10.0, cfg.rate_hz, 1,
                                 lambda v: setattr(cfg, "rate_hz", v))

        grid.addWidget(QLabel("Synth bend range (semitones):"), row, 0)
        range_spin = QDoubleSpinBox(); range_spin.setRange(0.5, 48.0)
        range_spin.setSingleStep(0.5); range_spin.setValue(cfg.bend_range_semitones)
        range_spin.valueChanged.connect(lambda v: setattr(cfg, "bend_range_semitones", v))
        grid.addWidget(range_spin, row, 1); row += 1

        grid.addWidget(QLabel("CC number:"), row, 0)
        cc_spin = QSpinBox(); cc_spin.setRange(0, 127); cc_spin.setValue(cfg.cc_number)
        cc_spin.valueChanged.connect(lambda v: setattr(cfg, "cc_number", v))
        grid.addWidget(cc_spin, row, 1); row += 1

        grid.addWidget(QLabel("Channel (1-16):"), row, 0)
        ch_spin = QSpinBox(); ch_spin.setRange(1, 16); ch_spin.setValue(cfg.channel + 1)
        ch_spin.valueChanged.connect(lambda v: setattr(cfg, "channel", v - 1))
        grid.addWidget(ch_spin, row, 1); row += 1

        return w

    def _build_modwheel_tab(self):
        cfg = self.app_config.modwheel
        w = QWidget()
        grid = QGridLayout(w)
        row = 0

        self.modwheel_enabled_cb = QCheckBox("Enabled")
        self.modwheel_enabled_cb.setChecked(cfg.enabled)
        self.modwheel_enabled_cb.toggled.connect(lambda v: setattr(cfg, "enabled", v))
        grid.addWidget(self.modwheel_enabled_cb, row, 0, 1, 2); row += 1

        grid.addWidget(QLabel("Source:"), row, 0)
        source_combo = QComboBox()
        source_combo.addItems(ALL_SOURCES)
        source_combo.setCurrentText(cfg.source)
        source_combo.currentTextChanged.connect(lambda v: setattr(cfg, "source", v))
        grid.addWidget(source_combo, row, 1); row += 1

        row = self._add_slider(grid, row, "Input min", 0.0, 1.0, cfg.input_min, 2,
                                 lambda v: setattr(cfg, "input_min", v))
        row = self._add_slider(grid, row, "Input max", 0.0, 1.0, cfg.input_max, 2,
                                 lambda v: setattr(cfg, "input_max", v))
        row = self._add_slider(grid, row, "Smoothing (ms)", 1, 500, cfg.smoothing_ms, 0,
                                 lambda v: setattr(cfg, "smoothing_ms", v))

        invert_cb = QCheckBox("Invert")
        invert_cb.setChecked(cfg.invert)
        invert_cb.toggled.connect(lambda v: setattr(cfg, "invert", v))
        grid.addWidget(invert_cb, row, 0, 1, 2); row += 1

        grid.addWidget(QLabel("CC number:"), row, 0)
        cc_spin = QSpinBox(); cc_spin.setRange(0, 127); cc_spin.setValue(cfg.cc_number)
        cc_spin.valueChanged.connect(lambda v: setattr(cfg, "cc_number", v))
        grid.addWidget(cc_spin, row, 1); row += 1

        grid.addWidget(QLabel("Channel (1-16):"), row, 0)
        ch_spin = QSpinBox(); ch_spin.setRange(1, 16); ch_spin.setValue(cfg.channel + 1)
        ch_spin.valueChanged.connect(lambda v: setattr(cfg, "channel", v - 1))
        grid.addWidget(ch_spin, row, 1); row += 1

        calibrate_btn = QPushButton("Calibrate (use current hand position as min)")
        calibrate_btn.clicked.connect(self._calibrate_modwheel_min)
        grid.addWidget(calibrate_btn, row, 0, 1, 2); row += 1

        return w

    def _add_slider(self, grid, row, label_text, minimum, maximum, initial, decimals, on_change):
        label, slider, scale = slider_row(label_text, minimum, maximum, initial, decimals)

        def _update(v):
            real = v / scale
            label.setText(f"{label_text}: {real:.{decimals}f}")
            on_change(real)

        slider.valueChanged.connect(_update)
        grid.addWidget(label, row, 0)
        grid.addWidget(slider, row, 1)
        return row + 1

    def _calibrate_modwheel_min(self):
        if self.state.latest_frame and self.state.latest_frame.landmarks:
            from motion_analysis import extract_scalar
            val = extract_scalar(self.state.latest_frame, self.app_config.modwheel.source)
            if val is not None:
                self.app_config.modwheel.input_min = val

    # ---------------------------------------------------------- lifecycle
    def _on_start_stop(self):
        if self.midi_engine is None:
            self._start()
        else:
            self._stop()

    def _start(self):
        input_name = self.input_combo.currentText()
        output_name = self.output_combo.currentText()
        try:
            self.midi_engine = MidiEngine(input_name, output_name)
            self.midi_engine.open()
        except Exception as e:
            self.status_label.setText(f"MIDI error: {e}")
            self.midi_engine = None
            return

        self.vibrato_lfo = VibratoPitchBend(self.midi_engine, self.app_config.vibrato)
        self.vibrato_lfo.start()

        # MIDI passthrough is now live. The camera is optional: if it fails,
        # notes keep flowing and we just report the problem.
        camera_error = None
        try:
            self.tracker = HandTracker(
                on_frame=self._on_hand_frame,
                camera_index=self.app_config.camera_index,
                on_preview_frame=self._on_preview_frame,
            )
            self.tracker.start()
        except Exception as e:
            camera_error = str(e)
            self.tracker = None

        self.start_button.setText("Stop")
        if camera_error:
            self.status_label.setText(
                f"MIDI passthrough running, but camera/hand tracking failed: {camera_error}"
            )
            self.status_label.setWordWrap(True)
        else:
            self.status_label.setText("Running")

    def _stop(self):
        if self.tracker:
            self.tracker.stop()
            self.tracker = None
        if self.vibrato_lfo:
            self.vibrato_lfo.stop()
            self.vibrato_lfo = None
        if self.midi_engine:
            self.midi_engine.close()
            self.midi_engine = None
        self.start_button.setText("Start")
        self.status_label.setText("Stopped")

    # ------------------------------------------------------ callbacks
    def _on_hand_frame(self, frame: HandFrame):
        # Called on the camera thread. Compute both mappings here (cheap,
        # ~30x/sec) and stash results; MIDI send happens right here too
        # since it's already off the Qt thread and low latency matters.
        self.state.latest_frame = frame

        vibrato_cc = self.vibrato_detector.update(frame)
        modwheel_cc = self.modwheel_mapper.update(frame)
        self.state.vibrato_cc = vibrato_cc
        self.state.modwheel_cc = modwheel_cc

        lfo = self.vibrato_lfo
        if lfo:
            lfo.set_input(vibrato_cc / 127.0, self.vibrato_detector.estimated_freq)

        if self.midi_engine:
            vcfg = self.app_config.vibrato
            mcfg = self.app_config.modwheel
            if vcfg.enabled and vcfg.output == "cc":
                self.midi_engine.send_cc(vcfg.channel, vcfg.cc_number, vibrato_cc)
            if mcfg.enabled:
                self.midi_engine.send_cc(mcfg.channel, mcfg.cc_number, modwheel_cc)

    def _on_preview_frame(self, frame_bgr, mp_result):
        # Draw landmarks onto the frame for the preview pane.
        if mp_result and mp_result.hand_landmarks:
            h, w = frame_bgr.shape[:2]
            for hand_landmarks in mp_result.hand_landmarks:
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                for (x, y) in pts:
                    cv2.circle(frame_bgr, (x, y), 3, (0, 255, 0), -1)
        self.state.preview_bgr = frame_bgr

    def _on_ui_tick(self):
        # Update plots
        self._vibrato_history.append(self.state.vibrato_cc)
        self._modwheel_history.append(self.state.modwheel_cc)
        self.vibrato_curve.setData(list(self._vibrato_history))
        self.modwheel_curve.setData(list(self._modwheel_history))

        # Update camera preview
        if self.state.preview_bgr is not None:
            rgb = cv2.cvtColor(self.state.preview_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(
                self.preview_label.width(), self.preview_label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation,
            )
            self.preview_label.setPixmap(pix)

    def closeEvent(self, event):
        self._stop()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
