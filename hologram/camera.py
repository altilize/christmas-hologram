"""Webcam capture and hand tracking, each on its own thread so rendering stays at 60 fps."""

import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = Path(__file__).parent.parent / 'assets' / 'hand_landmarker.task'


class Camera:
    def __init__(self, source=0):
        self.source = source
        self.frame, self.frame_id = None, 0  # latest BGR frame
        self.hands, self.hands_id = [], 0  # [(image landmarks 21x2, world landmarks 21x3)]
        self.error = ''
        self.running = True
        self.new = threading.Event()
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._capture, self._track)]
        for t in self.threads:
            t.start()

    def _open(self):
        if isinstance(self.source, str):
            return cv2.VideoCapture(self.source)
        cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture(self):
        while self.running:
            cap, misses = self._open(), 0
            while self.running and cap.isOpened() and misses < 10:
                ok, frame = cap.read()
                if not ok:
                    if isinstance(self.source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the video
                    misses += 1
                    continue
                misses = 0
                self.error = ''
                self.frame, self.frame_id = frame, self.frame_id + 1
                self.new.set()
                if isinstance(self.source, str):
                    time.sleep(1 / 30)
            cap.release()
            if self.running:
                self.error = 'Cannot open the camera. Close any other app using it.'
                time.sleep(1)

    def _track(self):
        try:
            tracker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(MODEL)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
        except Exception as e:
            self.error = f'Hand tracker failed to load: {e}'
            return
        last, stamp = 0, 0
        with tracker:
            while self.running:
                if not self.new.wait(0.2):
                    continue
                self.new.clear()
                frame, fid = self.frame, self.frame_id
                if fid == last:
                    continue
                last = fid
                h, w = frame.shape[:2]
                small = cv2.cvtColor(
                    cv2.resize(frame, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
                )
                stamp = max(stamp + 1, int(time.monotonic() * 1000))
                r = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=small), stamp)
                self.hands = [
                    (np.array([(p.x, p.y) for p in a]), np.array([(p.x, p.y, p.z) for p in b]))
                    for a, b in zip(r.hand_landmarks, r.hand_world_landmarks)
                ]
                self.hands_id += 1

    def close(self):
        self.running = False
        for t in self.threads:
            t.join(2)
