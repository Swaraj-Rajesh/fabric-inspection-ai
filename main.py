"""
Master Application Entry Point
AI Based Fabric Inspection System
IJRASET Volume 13 Issue V May 2025 (DOI: 10.22214/ijraset.2025.71305)
"""

import sys
import argparse
import time
import cv2
import signal
import threading

from src.config import FRAME_WIDTH, FRAME_HEIGHT
from src.camera_stream import CameraStream
from src.ai_engine import FabricAIEngine
from src.gpio_controller import GPIOController
from src.defect_logger import DefectLogger

def run_headless():
    """Runs fabric inspection in headless terminal CLI mode."""
    print("=" * 70)
    print(" 🧵 AI-BASED FABRIC INSPECTION SYSTEM (HEADLESS MODE)")
    print("=" * 70)

    camera = CameraStream()
    ai_engine = FabricAIEngine()
    gpio = GPIOController()
    logger = DefectLogger()

    gpio.start_motor()
    print("▶️ [SYSTEM] Inspection pipeline active. Press Ctrl+C to exit.")

    frame_count = 0
    defect_count = 0

    stop_flag = threading.Event()

    def signal_handler(sig, frame):
        print("\nCTRL+C detected. Shutting down system...")
        stop_flag.set()

    signal.signal(signal.SIGINT, signal_handler)

    try:
        while not stop_flag.is_set():
            ret, frame = camera.read_frame()
            if not ret:
                time.sleep(0.01)
                continue

            frame_count += 1
            annotated_frame, defect_detected, confidence, defect_info = ai_engine.process_frame(frame)

            if defect_detected:
                defect_count += 1
                cat = defect_info.get("type", "Surface Defect") if defect_info else "Defect"
                center = defect_info.get("center", (0, 0)) if defect_info else (0, 0)
                logger.log_defect(frame_count, cat, center, confidence)
                gpio.trigger_marking_sequence()

            if frame_count % 100 == 0:
                print(f"[STATUS] Frames: {frame_count} | Defects Found: {defect_count} | Mode: {gpio.gpio_mode}")

            time.sleep(0.01)

    finally:
        camera.release()
        gpio.cleanup()
        print("System shutdown complete.")

def run_gui():
    """Launches Tkinter GUI Operator Dashboard."""
    import tkinter as tk
    from src.gui_dashboard import FabricInspectionGUI

    root = tk.Tk()
    app = FabricInspectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

def main():
    parser = argparse.ArgumentParser(description="AI-Based Fabric Inspection System Entry Point")
    parser.add_argument("--gui", action="store_true", help="Launch Tkinter Operator Dashboard GUI")
    parser.add_argument("--train", action="store_true", help="Generate synthetic dataset and train TFLite model")
    args = parser.parse_args()

    if args.train:
        from src.train_model import train_and_export_model
        train_and_export_model()
    elif args.gui:
        run_gui()
    else:
        # Default to GUI if display available, else headless
        try:
            run_gui()
        except Exception as e:
            print(f"[MAIN] Unable to launch GUI ({e}). Falling back to Headless CLI Mode.")
            run_headless()

if __name__ == "__main__":
    main()
