"""
CNN Model Trainer & TensorFlow Lite Exporter
AI Based Fabric Inspection System
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from src.config import (
    BASE_DIR, MODELS_DIR, TFLITE_MODEL_PATH, H5_MODEL_PATH, MODEL_INPUT_SIZE
)
from src.dataset_generator import create_synthetic_dataset, DATASET_DIR

def train_and_export_model(epochs=10):
    """Trains lightweight CNN on fabric dataset and converts to TFLite for edge computing."""
    if not os.path.exists(DATASET_DIR):
        create_synthetic_dataset(num_samples_per_class=120)

    clean_dir = os.path.join(DATASET_DIR, "clean")
    defect_dir = os.path.join(DATASET_DIR, "defective")

    images, labels = [], []

    w, h = MODEL_INPUT_SIZE

    # Load Clean Images (Label 0)
    for fname in os.listdir(clean_dir):
        fpath = os.path.join(clean_dir, fname)
        img = cv2.imread(fpath)
        if img is not None:
            img = cv2.resize(img, (w, h))
            images.append(img)
            labels.append(0)

    # Load Defective Images (Label 1)
    for fname in os.listdir(defect_dir):
        fpath = os.path.join(defect_dir, fname)
        img = cv2.imread(fpath)
        if img is not None:
            img = cv2.resize(img, (w, h))
            images.append(img)
            labels.append(1)

    X = np.array(images, dtype=np.float32) / 255.0
    y = np.array(labels, dtype=np.float32)

    print(f"[TRAIN] Dataset loaded. Total samples: {len(X)} (Clean: {np.sum(y==0)}, Defective: {np.sum(y==1)})")

    # Build Lightweight CNN Model
    model = models.Sequential([
        layers.Input(shape=(h, w, 3)),
        layers.Conv2D(16, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    print("[TRAIN] Training CNN model...")
    model.fit(X, y, epochs=epochs, batch_size=16, validation_split=0.2)

    # Save Keras Model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(H5_MODEL_PATH)
    print(f"[TRAIN] Saved Keras model checkpoint to {H5_MODEL_PATH}")

    # Convert to TFLite
    print("[TRAIN] Converting model to TensorFlow Lite for Raspberry Pi 5 Edge Inference...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(TFLITE_MODEL_PATH, "wb") as f:
        f.write(tflite_model)

    print(f"✅ [TRAIN] Saved TFLite model to {TFLITE_MODEL_PATH} ({len(tflite_model)/1024:.1f} KB)")

if __name__ == "__main__":
    train_and_export_model()
