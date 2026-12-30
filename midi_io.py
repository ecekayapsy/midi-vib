"""
MIDI engine: reads real-time messages from the piano's MIDI input port and
forwards them unchanged to a virtual output port (IAC Driver on Mac), while
a separate producer (the vision/analysis pipeline) can inject CC messages
into the same output stream.

Design:
- One dedicated input thread using mido's callback-based input (low latency).
- One dedicated writer that owns the output port exclusively (avoids two
  threads writing to the same rtmidi port concurrently, which is not safe).
- A thread-safe queue.Queue feeds the writer from both the passthrough
  callback and the vision pipeline.
"""
import queue
import threading
import time
import mido


class MidiEngine:
    def __init__(self, input_name: str, output_name: str):
        self.input_name = input_name
        self.output_name = output_name

        self._out_queue: "queue.Queue[mido.Message]" = queue.Queue()
        self._in_port = None
        self._out_port = None
        self._writer_thread = None
        self._stop_event = threading.Event()

        # Track last sent CC value per (channel, cc_number) so we only send
        # on the wire when the value actually changes -- avoids flooding
        # the port with redundant identical CC messages every frame.
        self._last_cc_value = {}

    @staticmethod
    def list_ports():
        try:
            inputs = mido.get_input_names()
        except Exception:
            inputs = []
        try:
            outputs = mido.get_output_names()
        except Exception:
            outputs = []
        return {"inputs": inputs, "outputs": outputs}

    def open(self):
        self._in_port = mido.open_input(
            self.input_name, callback=self._on_input_message
        )
        self._out_port = mido.open_output(self.output_name)
        self._stop_event.clear()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True
        )
        self._writer_thread.start()

    def close(self):
        # Let queued messages (e.g. final note-offs / pitch-bend reset) go out first.
        deadline = time.time() + 0.3
        while not self._out_queue.empty() and time.time() < deadline:
            time.sleep(0.005)
        self._stop_event.set()
        if self._writer_thread:
            self._writer_thread.join(timeout=1.0)
        if self._in_port:
            self._in_port.close()
            self._in_port = None
        if self._out_port:
            self._out_port.close()
            self._out_port = None

    def _on_input_message(self, msg: mido.Message):
        # Called on mido's internal input thread. Just enqueue; keep this
        # callback as fast as possible.
        self._out_queue.put(msg)

    def _writer_loop(self):
        while not self._stop_event.is_set():
            try:
                msg = self._out_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if self._out_port is not None:
                self._out_port.send(msg)

    def send_cc(self, channel: int, cc_number: int, value: int):
        """Called from the analysis thread to inject a control-change message."""
        value = max(0, min(127, int(value)))
        key = (channel, cc_number)
        if self._last_cc_value.get(key) == value:
            return  # no change, skip redundant send
        self._last_cc_value[key] = value
        msg = mido.Message(
            "control_change", channel=channel, control=cc_number, value=value
        )
        self._out_queue.put(msg)

    def send_pitchbend(self, channel: int, value: int):
        """value: -8192..8191, for future MPE / pitch-bend vibrato use."""
        value = max(-8192, min(8191, int(value)))
        msg = mido.Message("pitchwheel", channel=channel, pitch=value)
        self._out_queue.put(msg)


if __name__ == "__main__":
    # quick manual smoke test: list available ports
    ports = MidiEngine.list_ports()
    print("Inputs: ", ports["inputs"])
    print("Outputs:", ports["outputs"])
