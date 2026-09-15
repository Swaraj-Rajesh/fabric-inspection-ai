"""
System Configuration & GPIO Pin Mappings
AI Based Fabric Inspection System
IJRASET Volume 13 Issue V May 2025 (DOI: 10.22214/ijraset.2025.71305)
"""

import os

# --- Base Directory Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# --- Model Paths ---
TFLITE_MODEL_PATH = os.path.join(MODELS_DIR, "fabric_defect_cnn.tflite")
H5_MODEL_PATH = os.path.join(MODELS_DIR, "fabric_defect_cnn.h5")

# --- Camera Settings ---
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30
MODEL_INPUT_SIZE = (128, 128)  # Input resolution for CNN model

# --- AI Detection Parameters ---
CONFIDENCE_THRESHOLD = 0.75  # Detection confidence cutoff
SPATIAL_DEBOUNCE_RADIUS = 80 # Pixel distance threshold to avoid duplicate marking

# --- GPIO Pin Definitions (Raspberry Pi 5 / Pi 4) ---
# Stepper Motor Driver (TB6600)
STEPPER_PUL_PIN = 23  # Pulse / Step pin
STEPPER_DIR_PIN = 24  # Direction pin
STEPPER_ENA_PIN = 25  # Enable pin (Active LOW or HIGH)

# Diaphragm Pump Driver (L298N)
PUMP_IN1_PIN = 14     # Motor direction IN1
PUMP_IN2_PIN = 15     # Motor direction IN2
PUMP_ENA_PIN = 18     # PWM Speed control pin

# --- Timing & Actuation Controls ---
MOTOR_PULSE_DELAY = 0.0009    # Pulse delay for stepper motor speed regulation
PRE_MARKING_DELAY = 0.500     # Wait 500ms after motor stop before marking (stabilization)
PUMP_MARKING_DURATION = 0.300 # Diaphragm pump active burst duration (seconds)
POST_MARKING_PAUSE = 1.000    # Pause before resuming fabric movement

# --- Logging & Storage ---
CSV_LOG_PATH = os.path.join(LOGS_DIR, "defect_log.csv")
