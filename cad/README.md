# 📐 Mechanical & CAD Assembly Specifications

This directory contains the 3D OpenSCAD parametric design files for the **AI-Based Fabric Inspection System** published in IJRASET (Volume 13 Issue V May 2025).

## 📂 Files Included

- **`fabric_inspection_system.scad`**: OpenSCAD 3D parametric assembly model containing frame dimensions, roller shafts, NEMA 23 stepper mount, Pi Camera bracket, diaphragm pump, and liquid marking nozzle.

## 🏗️ Structural Frame Specifications

| Subassembly | Specifications | Material / Type |
| :--- | :--- | :--- |
| **Main Chassis Frame** | 600 mm (W) x 400 mm (D) x 450 mm (H) | 2020 Aluminum Profile Extrusions |
| **Roller Shafts** | Dual parallel rollers (Ø 50mm, Length 360mm) | Machined Aluminum with Stainless Steel Core |
| **Bearings** | Pillow block flange bearings (KP08 / KFL08) | Cast Iron Housing + Chrome Steel Bearings |
| **Camera Mount** | Height-adjustable vertical mast (Height 380mm) | 2020 Aluminum + 3D Printed PETG Bracket |
| **Nozzle Pivot Arm** | Downstream position calibration bracket | Stainless Steel Arm + Silicone Tubing |
| **Fluid Drip Tray** | Placed directly beneath liquid nozzle | Polycarbonate Catch Tray |

## 🖥️ How to Render 3D CAD Model

1. Download and install [OpenSCAD](https://openscad.org/).
2. Open `cad/fabric_inspection_system.scad` in OpenSCAD.
3. Press **F5** for real-time preview or **F6** to compile and render full 3D geometry.
4. Export as `.STL` or `.3MF` for 3D printing or fabrication.
