"""
Defect Logging & Traceability Manager
AI Based Fabric Inspection System
"""

import os
import csv
import json
from datetime import datetime
from src.config import CSV_LOG_PATH, LOGS_DIR

class DefectLogger:
    """Logs detected fabric defects to CSV & JSON for quality audits."""

    def __init__(self, log_path=CSV_LOG_PATH):
        self.log_path = log_path
        os.makedirs(LOGS_DIR, exist_ok=True)
        self._init_csv()

    def _init_csv(self):
        """Ensures CSV file exists with proper headers."""
        if not os.path.exists(self.log_path):
            with open(self.log_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([
                    "Timestamp", "Frame_ID", "Defect_Type",
                    "Center_X", "Center_Y", "Confidence_Pct", "Status"
                ])

    def log_defect(self, frame_id, defect_type, center, confidence):
        """Logs a single defect event."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        cx, cy = center if center else (0, 0)
        conf_pct = round(confidence * 100, 2)

        record = [timestamp, frame_id, defect_type, cx, cy, conf_pct, "MARKED"]

        # Append to CSV
        try:
            with open(self.log_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(record)
            print(f"📝 [LOG] Saved defect log: {defect_type} at ({cx}, {cy}) | {conf_pct}%")
        except Exception as e:
            print(f"[LOG] Failed to write CSV log: {e}")

        return record

    def get_recent_logs(self, limit=20):
        """Returns recent defect logs."""
        logs = []
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, mode='r') as file:
                    reader = csv.DictReader(file)
                    logs = list(reader)[-limit:]
            except Exception as e:
                print(f"[LOG] Failed to read CSV log: {e}")
        return logs
