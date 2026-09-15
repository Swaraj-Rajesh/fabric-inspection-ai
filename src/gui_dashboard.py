"""
Real-time Operator GUI & Dashboard Interface
AI Based Fabric Inspection System
"""

import time
import cv2
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from src.camera_stream import CameraStream
from src.ai_engine import FabricAIEngine
from src.gpio_controller import GPIOController
from src.defect_logger import DefectLogger

class FabricInspectionGUI:
    """Tkinter GUI for real-time control, video streaming, defect tracking, and logging."""

    def __init__(self, root):
        self.root = root
        self.root.title("AI-Based Fabric Inspection System | PSG Polytechnic College")
        self.root.geometry("1100x750")
        self.root.configure(bg="#1e1e2e")

        # Initialize Core System Subsystems
        self.camera = CameraStream()
        self.ai_engine = FabricAIEngine()
        self.gpio = GPIOController()
        self.logger = DefectLogger()

        # State Variables
        self.is_inspecting = False
        self.total_frames = 0
        self.total_defects = 0
        self.inspection_speed_mpm = 25.0 # meters per minute
        self.current_status = "READY"

        self._build_ui()
        self.gpio.start_motor()

    def _build_ui(self):
        # Master Layout
        header = tk.Frame(self.root, bg="#11111b", padding=10)
        header.pack(fill=tk.X)

        title_label = tk.Label(
            header,
            text="AI-BASED AUTOMATED FABRIC INSPECTION SYSTEM",
            font=("Helvetica", 18, "bold"),
            fg="#cba6f7",
            bg="#11111b"
        )
        title_label.pack(side=tk.LEFT, padx=10)

        subtitle_label = tk.Label(
            header,
            text="Raspberry Pi 5 | TFLite CNN | NEMA 23 | Diaphragm Pump Marking",
            font=("Helvetica", 10, "italic"),
            fg="#a6adc8",
            bg="#11111b"
        )
        subtitle_label.pack(side=tk.RIGHT, padx=10)

        # Main Workspace Split
        main_content = tk.Frame(self.root, bg="#1e1e2e")
        main_content.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Left Column: Video Feed & Status Banner
        left_panel = tk.Frame(main_content, bg="#181825", relief=tk.RIDGE, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        # Status Indicator Banner
        self.status_banner = tk.Label(
            left_panel,
            text="● SYSTEM READY - CLICK START INSPECTION",
            font=("Helvetica", 14, "bold"),
            fg="#ffffff",
            bg="#45475a",
            pady=8
        )
        self.status_banner.pack(fill=tk.X)

        # Video Canvas
        self.video_label = tk.Label(left_panel, bg="#000000")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Right Column: Controls, Statistics & Defect Logs
        right_panel = tk.Frame(main_content, bg="#181825", width=380, relief=tk.RIDGE, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, expand=False)

        # Control Panel Box
        ctrl_box = tk.LabelFrame(
            right_panel, text=" System Controls ",
            font=("Helvetica", 11, "bold"), fg="#cba6f7", bg="#181825", padding=10
        )
        ctrl_box.pack(fill=tk.X, padx=10, pady=10)

        self.btn_start = tk.Button(
            ctrl_box, text="▶ START INSPECTION", font=("Helvetica", 11, "bold"),
            bg="#a6e3a1", fg="#11111b", activebackground="#94e2d5",
            command=self.start_inspection, height=2
        )
        self.btn_start.pack(fill=tk.X, pady=5)

        self.btn_stop = tk.Button(
            ctrl_box, text="⏹ STOP INSPECTION", font=("Helvetica", 11, "bold"),
            bg="#f38ba8", fg="#11111b", activebackground="#eba0ac",
            command=self.stop_inspection, state=tk.DISABLED, height=2
        )
        self.btn_stop.pack(fill=tk.X, pady=5)

        self.btn_pump_test = tk.Button(
            ctrl_box, text="💧 MANUAL PUMP TEST", font=("Helvetica", 10, "bold"),
            bg="#89b4fa", fg="#11111b", command=self.manual_pump_test
        )
        self.btn_pump_test.pack(fill=tk.X, pady=5)

        # Statistics Cards
        stats_box = tk.LabelFrame(
            right_panel, text=" Real-Time Metrics ",
            font=("Helvetica", 11, "bold"), fg="#cba6f7", bg="#181825", padding=10
        )
        stats_box.pack(fill=tk.X, padx=10, pady=5)

        self.lbl_frames = self._create_stat_row(stats_box, "Total Frames Analyzed:", "0")
        self.lbl_defects = self._create_stat_row(stats_box, "Defects Detected:", "0")
        self.lbl_speed = self._create_stat_row(stats_box, "Fabric Feed Speed:", f"{self.inspection_speed_mpm} m/min")
        self.lbl_backend = self._create_stat_row(stats_box, "AI Engine Backend:", self.ai_engine.backend)

        # Defect Log Table Box
        log_box = tk.LabelFrame(
            right_panel, text=" Recent Defect Log ",
            font=("Helvetica", 11, "bold"), fg="#cba6f7", bg="#181825", padding=10
        )
        log_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Treeview Table
        columns = ("time", "type", "conf")
        self.log_table = ttk.Treeview(log_box, columns=columns, show="headings", height=8)
        self.log_table.heading("time", text="Time")
        self.log_table.heading("type", text="Defect Category")
        self.log_table.heading("conf", text="Confidence")

        self.log_table.column("time", width=80)
        self.log_table.column("type", width=160)
        self.log_table.column("conf", width=70)
        self.log_table.pack(fill=tk.BOTH, expand=True)

    def _create_stat_row(self, parent, label_text, default_val):
        frame = tk.Frame(parent, bg="#181825")
        frame.pack(fill=tk.X, pady=2)
        lbl_title = tk.Label(frame, text=label_text, font=("Helvetica", 9), fg="#bac2de", bg="#181825")
        lbl_title.pack(side=tk.LEFT)
        lbl_val = tk.Label(frame, text=default_val, font=("Helvetica", 9, "bold"), fg="#a6e3a1", bg="#181825")
        lbl_val.pack(side=tk.RIGHT)
        return lbl_val

    def start_inspection(self):
        self.is_inspecting = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.status_banner.config(text="● INSPECTION RUNNING - FABRIC OK", bg="#a6e3a1", fg="#11111b")
        threading.Thread(target=self._inspection_loop, daemon=True).start()

    def stop_inspection(self):
        self.is_inspecting = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_banner.config(text="● INSPECTION PAUSED", bg="#45475a", fg="#ffffff")

    def manual_pump_test(self):
        messagebox.showinfo("Pump Test", "Triggering 12V diaphragm pump marking nozzle for 300ms...")
        self.gpio.trigger_marking_sequence()

    def _inspection_loop(self):
        while self.is_inspecting:
            ret, frame = self.camera.read_frame()
            if not ret:
                time.sleep(0.02)
                continue

            self.total_frames += 1

            # Process frame with AI Engine
            annotated_frame, defect_detected, confidence, defect_info = self.ai_engine.process_frame(frame)

            if defect_detected:
                self.total_defects += 1
                self.root.after(0, self._on_defect_detected, confidence, defect_info)
                # Actuate stepper motor stop & diaphragm pump marking sequence
                self.gpio.trigger_marking_sequence(
                    callback=lambda: self.root.after(0, self._reset_status_banner)
                )

            # Update Video Frame GUI
            self.root.after(0, self._update_gui_frame, annotated_frame)
            time.sleep(0.01)

    def _on_defect_detected(self, confidence, defect_info):
        self.status_banner.config(
            text=f"🚨 DEFECT DETECTED! HALTING FABRIC & MARKING ({confidence*100:.1f}%)",
            bg="#f38ba8", fg="#11111b"
        )
        self.lbl_defects.config(text=str(self.total_defects))

        # Log defect to CSV and GUI table
        category = defect_info.get("type", "Fabric Defect") if defect_info else "Surface Defect"
        center = defect_info.get("center", (0, 0)) if defect_info else (0, 0)
        rec = self.logger.log_defect(self.total_frames, category, center, confidence)

        # Add row to Treeview
        t_stamp = time.strftime("%H:%M:%S")
        self.log_table.insert("", 0, values=(t_stamp, category, f"{confidence*100:.1f}%"))

    def _reset_status_banner(self):
        if self.is_inspecting:
            self.status_banner.config(text="● INSPECTION RUNNING - FABRIC OK", bg="#a6e3a1", fg="#11111b")

    def _update_gui_frame(self, frame):
        self.lbl_frames.config(text=str(self.total_frames))
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_frame)
        img = img.resize((620, 440), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.config(image=imgtk)

    def on_closing(self):
        self.is_inspecting = False
        self.camera.release()
        self.gpio.cleanup()
        self.root.destroy()
