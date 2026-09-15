# 🛒 Complete Bill of Materials (BOM)

Comprehensive component listing for the **AI-Based Fabric Inspection System** published in IJRASET (Volume 13 Issue V May 2025).

---

## 📦 Component Specification Table

| S.No | Component | Model / Specs | Qty | Key Function |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **Central Processor** | Raspberry Pi 5 (8GB RAM, Quad-core ARM Cortex-A76 @ 2.4GHz) | 1 | AI inference host (TFLite CNN) & GPIO controller |
| **2** | **Camera Sensor** | Raspberry Pi Camera Module V2 (8MP Sony IMX219) | 1 | High-resolution fabric surface video acquisition |
| **3** | **Fabric Feed Motor** | NEMA 23 Bipolar Stepper Motor (1.26 Nm Torque, 2.8A) | 1 | Moves fabric roll at controlled speed (20-40 m/min) |
| **4** | **Stepper Driver** | TB6600 Microstep Driver (9-42V DC, 4.0A Peak) | 1 | Regulates motor steps via Raspberry Pi PWM |
| **5** | **Marking Pump** | 12V Mini Diaphragm Pump (Food-grade, 2.0 L/min) | 1 | Dispenses washable dye onto defect coordinates |
| **6** | **Pump Driver** | L298N Dual H-Bridge Motor Driver | 1 | Drives 12V pump motor via GPIO PWM pulse |
| **7** | **Power Supply** | Dual Output SMPS (5V 5A / 12V 10A) | 1 | Regulated power distribution for logic & actuators |
| **8** | **Structural Frame** | 2020 T-Slot Aluminum Profile Extrusions (600x400x450mm) | 1 set | Rigid vibration-free machine frame |
| **9** | **Roller Bearings** | KP08 Pillow Block Bearings (8mm Bore) | 4 | backlash-free smooth roller rotation |
| **10**| **Liquid Nozzle** | Fine Atomizing Nozzle + Silicone Tubing | 1 | Precision liquid dye delivery without splatter |
| **11**| **Wiring & Sleeving** | 22 AWG Jumper Wires & Cable Management Sleeves | 30 | Electrical connections and noise shielding |
