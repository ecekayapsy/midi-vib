"""
Camera capture + MediaPipe hand landmark detection, running in its own thread.

Uses the modern MediaPipe Tasks API (mediapipe>=0.10.9), which requires a
model file on disk. Download it once with:

    curl -L -o hand_landmarker.task \\
      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

and place it next to this file (or point MODEL_PATH at wherever you put it).

Landmark indices (21 per hand), per MediaPipe's hand model:
    0  wrist
    1-4   thumb (CMC, MCP, IP, TIP)
    5-8   index finger (MCP, PIP, DIP, TIP)
    9-12  middle finger
    13-16 ring finger
    17-20 pinky
"""
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

WRIST = 0
MIDDLE_MCP = 9


@dataclass
class HandFrame:
    timestamp: float
    landmarks: list  # list of (x, y, z) normalized coords, len 21, or None
    handedness: Optional[str]  # "Left" | "Right" | None


class HandTracker:
    """
    Runs camera capture + landmark detection in a background thread and
    invokes `on_frame(HandFrame)` for every processed frame. `on_frame` is
    called from the tracker's own thread -- keep it fast and non-blocking,
    or hand the data off to a queue.
    """

    def __init__(
        self,
        on_frame: Callable[[HandFrame], None],
        camera_index: int = 0,
        model_path: str = MODEL_PATH,
        num_hands: int = 2,
        on_preview_frame: Optional[Callable] = None,
    ):
        self.on_frame = on_frame
        self.on_preview_frame = on_preview_frame  # optional: raw BGR frame for GUI preview
        self.camera_index = camera_index
        self.model_path = model_path
        self.num_hands = num_hands

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._landmarker = None
        self._cap = None

    def start(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Hand landmark model not found at {self.model_path}.\n"
                "Download it with:\n"
                "  curl -L -o hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task"
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}")

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None

    def _loop(self):
        start_time = time.time()
        while not self._stop_event.is_set():
            ok, frame_bgr = self._cap.read()
            if not ok:
                continue

            # Mirror horizontally so movement feels natural to the player
            # (like looking in a mirror), purely cosmetic for the preview.
            frame_bgr = cv2.flip(frame_bgr, 1)

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)

            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

            hand_frame = self._result_to_frame(result)
            self.on_frame(hand_frame)

            if self.on_preview_frame is not None:
                self.on_preview_frame(frame_bgr, result)

    def _result_to_frame(self, result) -> HandFrame:
        landmarks = None
        handedness = None
        if result.hand_landmarks:
            # Take the first detected hand for now. Multi-hand support
            # (e.g. tracking left vs right differently) can select by
            # result.handedness[i][0].category_name instead of index 0.
            lm_list = result.hand_landmarks[0]
            landmarks = [(lm.x, lm.y, lm.z) for lm in lm_list]
            if result.handedness:
                handedness = result.handedness[0][0].category_name
        return HandFrame(timestamp=time.time(), landmarks=landmarks, handedness=handedness)


if __name__ == "__main__":
    # Quick manual smoke test: prints wrist position for ~5 seconds.
    def _print_frame(hf: HandFrame):
        if hf.landmarks:
            wx, wy, wz = hf.landmarks[WRIST]
            print(f"wrist=({wx:.3f},{wy:.3f}) hand={hf.handedness}")

    tracker = HandTracker(on_frame=_print_frame)
    tracker.start()
    time.sleep(5)
    tracker.stop()
