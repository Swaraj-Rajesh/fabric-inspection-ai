# ⚡ Electrical Circuit Schematics & GPIO Pinouts

Detailed wiring diagram and hardware interface guide for the **AI-Based Fabric Inspection System**.

---

## 🔌 Complete System Block Diagram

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

---

## 📌 GPIO Pin Allocation (Raspberry Pi 5)

| Subsystem | Component Pin | Raspberry Pi 5 GPIO Pin | Header Pin # | Function |
| :--- | :--- | :--- | :--- | :--- |
| **TB6600 Stepper Driver** | `PUL+` (Step Pulse) | GPIO 23 | Pin 16 | Step Pulse Signal (PWM) |
| | `DIR+` (Direction) | GPIO 24 | Pin 18 | Direction Control (1 = FWD) |
| | `ENA+` (Enable) | GPIO 25 | Pin 22 | Motor Driver Enable (0 = EN) |
| | `PUL-`, `DIR-`, `ENA-`| Ground (GND) | Pin 20 / 14 | Common Signal Ground |
| **L298N Pump Driver** | `IN1` (Direction 1) | GPIO 14 | Pin 8 | Pump Direction High |
| | `IN2` (Direction 2) | GPIO 15 | Pin 10 | Pump Direction Low |
| | `ENA` (PWM Speed) | GPIO 18 | Pin 12 | PWM Speed Control (100% duty) |
| | `GND` | Ground (GND) | Pin 6 | Common Power Ground |
| **Pi Camera V2** | CSI Ribbon Cable | CAM/DISP Port | CAM0 | 8MP High-Speed Image Stream |

---

## ⚡ Power Supply & Voltage Regulation

- **Logic Power (5V DC)**: Supplies Raspberry Pi 5, Camera V2, and driver signal logic.
- **Actuation Power (12V DC)**: Supplies TB6600 Stepper Driver (for NEMA 23 motor) and L298N Driver (for 12V mini diaphragm pump).
- **Isolation**: Optocoupler isolation inside TB6600 prevents high-voltage motor back-EMF spikes from affecting Raspberry Pi 5 GPIO lines.
