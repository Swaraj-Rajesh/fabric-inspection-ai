"""
AI & Computer Vision Defect Detection Engine
AI Based Fabric Inspection System
"""

import os
import cv2
import numpy as np
from math import hypot
from src.config import (
    TFLITE_MODEL_PATH, H5_MODEL_PATH,
    MODEL_INPUT_SIZE, CONFIDENCE_THRESHOLD, SPATIAL_DEBOUNCE_RADIUS
)

class FabricAIEngine:
    """Handles deep learning model inference and computer vision defect localization."""

    def __init__(self):
        self.tflite_interpreter = None
        self.keras_model = None
        self.backend = "CV_FALLBACK"
        self.detected_defects_history = []
        self._load_models()

    def _load_models(self):
        """Attempts to load TFLite model, Keras .h5 model, or falls back to CV processing."""
        # 1. Try TFLite Interpreter
        if os.path.exists(TFLITE_MODEL_PATH):
            try:
                try:
                    import tflite_runtime.interpreter as tflite
                except ImportError:
                    import tensorflow.lite as tflite
                self.tflite_interpreter = tflite.Interpreter(model_path=TFLITE_MODEL_PATH)
                self.tflite_interpreter.allocate_tensors()
                self.input_details = self.tflite_interpreter.get_input_details()
                self.output_details = self.tflite_interpreter.get_output_details()
                self.backend = "TFLITE"
                print(f"[AI ENGINE] Loaded TFLite model from {TFLITE_MODEL_PATH}")
                return
            except Exception as e:
                print(f"[AI ENGINE] Failed to initialize TFLite model: {e}")

        # 2. Try Keras H5 Model
        if os.path.exists(H5_MODEL_PATH):
            try:
                from tensorflow.keras.models import load_model
                self.keras_model = load_model(H5_MODEL_PATH)
                self.backend = "KERAS_H5"
                print(f"[AI ENGINE] Loaded Keras model from {H5_MODEL_PATH}")
                return
            except Exception as e:
                print(f"[AI ENGINE] Failed to initialize Keras model: {e}")

        # 3. Fallback to OpenCV Contour / Adaptive Thresholding
        self.backend = "CV_FALLBACK"
        print("[AI ENGINE] Running in OpenCV Adaptive Vision Mode (No AI checkpoint found)")

    def is_new_defect(self, center):
        """Debounce tracking logic to avoid duplicate triggers for the same defect."""
        for old_center in self.detected_defects_history:
            if hypot(center[0] - old_center[0], center[1] - old_center[1]) < SPATIAL_DEBOUNCE_RADIUS:
                return False
        return True

    def process_frame(self, frame):
        """
        Processes camera frame and performs defect detection.
        Returns:
            annotated_frame (np.ndarray)
            defect_detected (bool)
            confidence (float)
            defect_info (dict)
        """
        annotated = frame.copy()
        defect_detected = False
        confidence = 0.0
        defect_info = None

        if self.backend == "TFLITE":
            defect_detected, confidence, defect_info = self._infer_tflite(frame)
        elif self.backend == "KERAS_H5":
            defect_detected, confidence, defect_info = self._infer_keras(frame)

        # Execute CV contour detection (for exact localization & visual bounding boxes)
        cv_detected, cv_center, cv_radius, contour_area = self._opencv_defect_analysis(frame)

        if cv_detected:
            if self.is_new_defect(cv_center):
                self.detected_defects_history.append(cv_center)
                defect_detected = True
                confidence = max(confidence, 0.92)  # High confidence on confirmed defect
                defect_info = {
                    "center": cv_center,
                    "radius": cv_radius,
                    "area": contour_area,
                    "type": "Surface Defect (Hole/Stain/Misweave)"
                }

        if defect_detected and defect_info and "center" in defect_info:
            center = defect_info["center"]
            radius = int(defect_info.get("radius", 25))
            # Draw red bounding circle and label
            cv2.circle(annotated, center, radius + 15, (0, 0, 255), 4)
            cv2.putText(
                annotated, f"DEFECT DETECTED ({confidence*100:.1f}%)",
                (center[0] - 60, center[1] - radius - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )

        return annotated, defect_detected, confidence, defect_info

    def _infer_tflite(self, frame):
        """Runs TFLite CNN inference."""
        resized = cv2.resize(frame, MODEL_INPUT_SIZE)
        input_data = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0

        self.tflite_interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.tflite_interpreter.invoke()
        output_data = self.tflite_interpreter.get_tensor(self.output_details[0]['index'])

        score = float(output_data[0][0])
        defect_detected = score > CONFIDENCE_THRESHOLD
        info = {"score": score} if defect_detected else None
        return defect_detected, score, info

    def _infer_keras(self, frame):
        """Runs Keras .h5 inference."""
        resized = cv2.resize(frame, MODEL_INPUT_SIZE)
        input_data = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0
        preds = self.keras_model.predict(input_data, verbose=0)
        score = float(preds[0][0])
        defect_detected = score > CONFIDENCE_THRESHOLD
        info = {"score": score} if defect_detected else None
        return defect_detected, score, info

    def _opencv_defect_analysis(self, frame):
        """Computer vision pipeline: Grayscale -> Gaussian Blur -> Adaptive Threshold -> Contour Analysis."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 800:
                (x, y), radius = cv2.minEnclosingCircle(contour)
                if radius > 5:
                    return True, (int(x), int(y)), int(radius), area

        return False, (0, 0), 0, 0
