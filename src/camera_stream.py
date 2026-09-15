"""
Unified Camera Streaming Module (Pi Camera V2 & OpenCV Video Capture)
AI Based Fabric Inspection System
"""

import time
import cv2
import numpy as np
from src.config import FRAME_WIDTH, FRAME_HEIGHT, FPS

class CameraStream:
    """Manages high-framerate image acquisition from Pi Camera V2 or USB Camera."""

    def __init__(self, camera_idx=0):
        self.camera_idx = camera_idx
        self.use_picamera = False
        self.cap = None
        self.picam2 = None
        self._init_camera()

    def _init_camera(self):
        try:
            from picamera2 import Picamera2
            self.picam2 = Picamera2()
            config = self.picam2.create_preview_configuration(
                main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"}
            )
            self.picam2.configure(config)
            self.picam2.start()
            self.use_picamera = True
            time.sleep(1)
            print("[CAMERA] Successfully initialized Raspberry Pi Camera V2 via Picamera2")
            return
        except (ImportError, Exception) as e:
            print(f"[CAMERA] Picamera2 unavailable ({e}). Falling back to OpenCV VideoCapture...")

        try:
            self.cap = cv2.VideoCapture(self.camera_idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, FPS)
            if self.cap.isOpened():
                self.use_picamera = False
                print(f"[CAMERA] Successfully initialized OpenCV VideoCapture (Device {self.camera_idx})")
                return
        except Exception as e:
            print(f"[CAMERA] Failed to open OpenCV video capture device: {e}")

        print("[CAMERA] No physical camera found. Enabling Synthetic Test Stream.")
        self.cap = None

    def read_frame(self):
        """Captures and returns the latest video frame as a BGR numpy array."""
        if self.use_picamera and self.picam2:
            try:
                frame_rgb = self.picam2.capture_array()
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                return True, frame_bgr
            except Exception:
                pass

        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return True, frame

        # Fallback: Synthetic Fabric Texture Generator (for testing without camera)
        return True, self._generate_synthetic_fabric_frame()

    def _generate_synthetic_fabric_frame(self):
        """Generates a realistic moving fabric texture image with occasional simulated defects."""
        frame = np.ones((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8) * 220
        # Add subtle fabric weave texture lines
        for y in range(0, FRAME_HEIGHT, 8):
            cv2.line(frame, (0, y), (FRAME_WIDTH, y), (200, 200, 200), 1)
        for x in range(0, FRAME_WIDTH, 8):
            cv2.line(frame, (x, 0), (x, FRAME_HEIGHT), (200, 200, 200), 1)

        # Inject periodic defect simulation for demo purposes
        t = time.time()
        if int(t) % 15 in [5, 6]: # Defect appears every 15 seconds for 2 sec
            cv2.circle(frame, (320, 240), 18, (40, 40, 40), -1) # Simulated hole/stain
            cv2.putText(frame, "SIMULATED FABRIC DEFECT", (180, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame

    def release(self):
        """Releases camera resources."""
        if self.use_picamera and self.picam2:
            try:
                self.picam2.stop()
            except Exception:
                pass
        if self.cap and self.cap.isOpened():
            self.cap.release()
        print("[CAMERA] Released camera resources.")
