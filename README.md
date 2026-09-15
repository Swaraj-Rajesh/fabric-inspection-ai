# 🧵 AI-Based Automated Fabric Inspection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-2.13%2B-FF6F00.svg)](https://www.tensorflow.org/lite)
[![Raspberry Pi 5](https://img.shields.io/badge/Platform-Raspberry%20Pi%205-C51A4A.svg)](https://www.raspberrypi.com/)
[![Publication DOI](https://img.shields.io/badge/Publication-IJRASET%20Vol.%2013%20May%202025-006699.svg)](https://doi.org/10.22214/ijraset.2025.71305)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An industrial-grade, AI-powered automated fabric defect detection and physical liquid-marking system developed at **PSG Polytechnic College** and published in **IJRASET (May 2025)**. 

The system utilizes an edge-computed **Raspberry Pi 5** paired with a **Pi Camera Module V2**, a **NEMA 23 Stepper Motor** with TB6600 driver, and a **12V Diaphragm Pump** driven by an L298N H-Bridge to detect surface defects in real-time (>92.4% accuracy, <500ms latency), halt fabric motion, and apply washable liquid dye directly over defective regions.

---

## 📄 Published Research Paper Citation

This project is officially published in the **International Journal for Research in Applied Science & Engineering Technology (IJRASET)**:

- **Title**: *AI Based Fabric Inspection System*
- **Authors**: Sujatha D., Swaraj R.S., Atitya Ram S., Adhith S., Girishwaran S., Athiyavan Snovas
- **Department**: Department of Mechatronics Engineering, PSG Polytechnic College, Coimbatore, India
- **Volume & Issue**: Volume 13, Issue V, May 2025 | **ISSN**: 2321-9653
- **DOI**: [10.22214/ijraset.2025.71305](https://doi.org/10.22214/ijraset.2025.71305)

---

## ⚡ Key Highlights & Experimental Performance

- **Detection Accuracy**: **92.4%** classification accuracy across 500+ fabric samples (cotton, synthetic blends, textured weaves).
- **Precision & Recall**: **91.6% Precision**, **93.2% Recall**.
- **Real-Time Latency**: **< 500 ms** per frame edge inference on Raspberry Pi 5 using TensorFlow Lite.
- **Speed & Efficiency**: Increased inspection speed from 10–15 m/min (manual) to **20–40+ m/min** (automated), achieving a **>60% reduction in total inspection time**.
- **Synchronized Actuation**: 500ms stabilization delay post-halt followed by a 300ms liquid marking pulse to prevent dye splatter and positional inaccuracy.

---

## 🏗️ Hardware Architecture & Component Overview

```text
               +-------------------------------------------+
               |        DUAL OUTPUT SMPS (5V & 12V)        |
               +--------------------+----------------------+
                                    |
            +-----------------------+-----------------------+
            | 5V DC (Logic)                                 | 12V DC (Power)
            v                                               v
  +-------------------+                           +-------------------+
  |  Raspberry Pi 5   |                           | TB6600 Stepper Dr.|
  |  (Central Micro)  |<--- Micro-HDMI / USB ---->| (Powers NEMA 23)  |
  +----+---------+----+                           +---------+---------+
       |         |                                          |
       | GPIO    | CSI Rib.                                 v
       v         v                                   +--------------+
  +----+---+  +--+-------+                           | NEMA 23 Motor|
  | L298N  |  | Pi Cam V2|                           | (Rolls Fabric|
  | Driver |  |  (8MP)   |                           +--------------+
  +----+---+  +----------+
       |
       v (12V Power Pulse)
  +----+------------------+
  | 12V Diaphragm Pump    |
  | & Marking Nozzle      |
  +-----------------------+
```

| Component | Specification | Quantity | Role in System |
| :--- | :--- | :---: | :--- |
| **Processor** | Raspberry Pi 5 (8GB RAM) | 1 | Central control, AI model inference, GPIO signaling |
| **Camera** | Raspberry Pi Camera Module V2 (8MP) | 1 | High-speed surface image acquisition (640x480 @ 30 FPS) |
| **Stepper Motor** | NEMA 23 Bipolar Motor (1.26 Nm) | 1 | Motorized fabric roller drive |
| **Stepper Driver** | TB6600 Microstep Driver | 1 | PWM speed regulation & instant halt signals |
| **Marking Pump** | 12V Mini Diaphragm Pump | 1 | Dispenses washable dye onto defect coordinates |
| **Pump Driver** | L298N Dual H-Bridge Driver | 1 | H-bridge power control for diaphragm pump |
| **Frame** | 2020 Aluminum Extrusion Profiles | 1 Set | Rigid structural enclosure (600x400x450mm) |
| **Power Supply** | Dual Output SMPS (5V 5A / 12V 10A) | 1 | Dual voltage regulation for logic and power actuators |

---

## 📂 Repository Structure

```text
fabric-inspection-ai/
├── cad/
│   ├── fabric_inspection_system.scad # 3D OpenSCAD parametric CAD model
│   └── README.md                     # Mechanical assembly & 3D rendering guide
├── docs/
│   ├── CIRCUIT_SCHEMATIC.md          # Complete GPIO pinouts & wiring diagram
│   ├── HARDWARE_BOM.md               # Detailed Bill of Materials (BOM)
│   └── IJRASET_PAPER_SUMMARY.md      # Summary of IJRASET research paper
├── models/
│   ├── fabric_defect_cnn.tflite      # Optimized TensorFlow Lite model for RPi 5
│   └── fabric_defect_cnn.h5          # Keras checkpoint weights
├── src/
│   ├── __init__.py                   # Package initialization
│   ├── config.py                     # Pin definitions, delays, and thresholds
│   ├── gpio_controller.py            # Stepper & Pump hardware driver (lgpio/RPi.GPIO/Mock)
│   ├── ai_engine.py                  # TFLite CNN inference & OpenCV contour fallback
│   ├── camera_stream.py              # Picamera2 & OpenCV video capture module
│   ├── gui_dashboard.py              # Real-time operator Tkinter GUI
│   ├── defect_logger.py              # CSV/JSON defect log & audit traceability
│   ├── dataset_generator.py          # Synthetic fabric dataset generator
│   └── train_model.py                # CNN training & TFLite conversion script
├── main.py                           # Master application entry point
├── requirements.txt                  # Python package requirements
├── LICENSE                           # MIT License
├── .gitignore                        # Git ignore rules
└── README.md                         # Master documentation
```

---

## 💻 Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/Swaraj-Rajesh/fabric-inspection-ai.git
cd fabric-inspection-ai
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 3. Raspberry Pi 5 GPIO Dependencies (On Raspberry Pi OS)
```bash
sudo apt update
sudo apt install -y python3-lgpio python3-opencv python3-pil.imagetk
```

---

## 🚀 How to Run

### Option A: Launch Operator Dashboard GUI (Recommended)
Launches the full interactive Tkinter GUI with live camera feed, "FABRIC OK" / "DEFECT DETECTED" banner, real-time counters, manual pump test button, and log table:
```bash
python main.py --gui
```

### Option B: Run Headless Inspection CLI Mode
For automated 24/7 industrial execution without a display monitor:
```bash
python main.py
```

### Option C: Train Custom CNN Model & Export TFLite
Generates synthetic fabric dataset samples, trains a lightweight CNN model, and exports `models/fabric_defect_cnn.tflite`:
```bash
python main.py --train
```

---

## 📜 License

Distributed under the [MIT License](LICENSE).
