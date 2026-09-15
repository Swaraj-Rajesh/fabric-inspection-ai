"""
Synthetic Fabric Defect Dataset Generator
AI Based Fabric Inspection System
"""

import os
import cv2
import numpy as np
import random
from src.config import BASE_DIR, MODEL_INPUT_SIZE

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

def create_synthetic_dataset(num_samples_per_class=100):
    """Generates synthetic fabric dataset (Clean vs Defective)."""
    clean_dir = os.path.join(DATASET_DIR, "clean")
    defect_dir = os.path.join(DATASET_DIR, "defective")

    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(defect_dir, exist_ok=True)

    print(f"[DATASET] Generating {num_samples_per_class} clean and defective fabric images...")

    w, h = MODEL_INPUT_SIZE

    for i in range(num_samples_per_class):
        # 1. Base Fabric Texture
        base_color = random.randint(180, 230)
        img = np.ones((h, w, 3), dtype=np.uint8) * base_color

        # Add vertical/horizontal weave lines
        grid_step = random.choice([4, 6, 8])
        for y in range(0, h, grid_step):
            cv2.line(img, (0, y), (w, y), (base_color - 20, base_color - 20, base_color - 20), 1)
        for x in range(0, w, grid_step):
            cv2.line(img, (x, 0), (x, h), (base_color - 20, base_color - 20, base_color - 20), 1)

        # Save Clean Sample
        clean_path = os.path.join(clean_dir, f"clean_{i:04d}.jpg")
        cv2.imwrite(clean_path, img)

        # 2. Defective Sample (Add Hole, Stain, or Misweave)
        defective_img = img.copy()
        defect_type = random.choice(["hole", "stain", "misweave", "thread"])

        cx, cy = random.randint(30, w - 30), random.randint(30, h - 30)

        if defect_type == "hole":
            radius = random.randint(8, 18)
            cv2.circle(defective_img, (cx, cy), radius, (30, 30, 30), -1)
        elif defect_type == "stain":
            radius = random.randint(10, 22)
            cv2.circle(defective_img, (cx, cy), radius, (100, 80, 50), -1)
            cv2.GaussianBlur(defective_img, (7, 7), 0)
        elif defect_type == "misweave":
            cv2.line(defective_img, (cx - 20, cy), (cx + 20, cy + 10), (10, 10, 10), 3)
        elif defect_type == "thread":
            pts = np.array([[cx-15, cy-15], [cx, cy+10], [cx+15, cy-10]], np.int32)
            cv2.polylines(defective_img, [pts], False, (20, 20, 20), 2)

        defective_path = os.path.join(defect_dir, f"defect_{i:04d}.jpg")
        cv2.imwrite(defective_path, defective_img)

    print(f"[DATASET] Generation complete. Files saved to {DATASET_DIR}")

if __name__ == "__main__":
    create_synthetic_dataset()
