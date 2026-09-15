// ==============================================================================
// AI-BASED AUTOMATED FABRIC INSPECTION SYSTEM - 3D PARAMETRIC CAD MODEL
// Publication: IJRASET Volume 13 Issue V May 2025 (DOI: 10.22214/ijraset.2025.71305)
// OpenSCAD Parametric Design Model
// ==============================================================================

$fn = 32;

// --- System Dimensions (mm) ---
frame_w = 600;   // Frame Width
frame_d = 400;   // Frame Depth
frame_h = 450;   // Frame Height
alum_size = 20;  // 2020 Aluminum Extrusion Profile

roller_r = 25;   // Fabric Roller Radius
roller_l = 360;  // Roller Length

// Module Colors
color_alum = [0.75, 0.75, 0.78];
color_fabric = [0.2, 0.4, 0.8, 0.85];
color_motor = [0.2, 0.2, 0.25];
color_camera = [0.1, 0.7, 0.3];
color_rpi = [0.8, 0.1, 0.2];
color_pump = [0.3, 0.3, 0.3];
color_nozzle = [0.9, 0.8, 0.1];

module aluminum_bar(len) {
    color(color_alum)
    cube([alum_size, alum_size, len], center=false);
}

// --- Main Structural Aluminum Frame ---
module main_frame() {
    // 4 Vertical Pillars
    for (x = [0, frame_w - alum_size]) {
        for (y = [0, frame_d - alum_size]) {
            translate([x, y, 0]) aluminum_bar(frame_h);
        }
    }
    // Bottom Horizontal Beams
    for (y = [0, frame_d - alum_size]) {
        translate([0, y, 0]) rotate([0, 90, 0]) aluminum_bar(frame_w);
    }
    for (x = [0, frame_w - alum_size]) {
        translate([x, 0, 0]) rotate([-90, 0, 0]) aluminum_bar(frame_d);
    }
    // Top Horizontal Beams
    for (y = [0, frame_d - alum_size]) {
        translate([0, y, frame_h - alum_size]) rotate([0, 90, 0]) aluminum_bar(frame_w);
    }
    for (x = [0, frame_w - alum_size]) {
        translate([x, 0, frame_h - alum_size]) rotate([-90, 0, 0]) aluminum_bar(frame_d);
    }
}

// --- Fabric Roller Assembly with Pillow Block Bearings ---
module roller_assembly() {
    color([0.85, 0.85, 0.85])
    translate([100, frame_d/2, 200]) rotate([90, 0, 0]) cylinder(r=roller_r, h=roller_l, center=true);

    color([0.85, 0.85, 0.85])
    translate([500, frame_d/2, 200]) rotate([90, 0, 0]) cylinder(r=roller_r, h=roller_l, center=true);

    // Fabric Sheet Path
    color(color_fabric)
    translate([100, (frame_d - roller_l)/2, 225]) cube([400, roller_l, 2]);
}

// --- NEMA 23 Stepper Motor & TB6600 Driver ---
module stepper_motor() {
    color(color_motor) {
        translate([60, frame_d/2 - roller_l/2 - 40, 175]) cube([56, 56, 56]);
        translate([60 + 28, frame_d/2 - roller_l/2 - 10, 175 + 28]) rotate([-90, 0, 0]) cylinder(r=4, h=30);
    }
}

// --- Raspberry Pi Camera V2 & Mounting Bracket ---
module camera_assembly() {
    // Vertical Support Pole
    color(color_alum)
    translate([frame_w/2 - 10, frame_d/2 - 10, 225]) cube([20, 20, 180]);

    // Cross Arm Bracket
    color(color_alum)
    translate([frame_w/2 - 100, frame_d/2 - 10, 400]) cube([200, 20, 20]);

    // Pi Camera Module V2
    color(color_camera) {
        translate([frame_w/2 - 15, frame_d/2 - 15, 380]) cube([30, 30, 10]);
        translate([frame_w/2, frame_d/2, 370]) cylinder(r=6, h=10);
    }
}

// --- 12V Diaphragm Pump & Liquid Marking Nozzle ---
module marking_system() {
    // Mini Diaphragm Pump
    color(color_pump)
    translate([frame_w/2 + 80, 40, 240]) cube([70, 40, 45]);

    // Marking Nozzle over fabric
    color(color_nozzle) {
        translate([frame_w/2 + 90, frame_d/2, 280]) cylinder(r=8, h=40);
        translate([frame_w/2 + 90, frame_d/2, 270]) cylinder(r=2, h=10);
    }
}

// --- Raspberry Pi 5 & Electronics Enclosure ---
module electronics_box() {
    color(color_rpi)
    translate([20, 20, 20]) cube([120, 90, 40]);
}

// --- Complete Assembly Render ---
module build_full_system() {
    main_frame();
    roller_assembly();
    stepper_motor();
    camera_assembly();
    marking_system();
    electronics_box();
}

build_full_system();
