"""CEDAR signature verification model and output decoding."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "artifacts" / "signature" / "cedar_signature_cnn.keras"
METADATA_PATH = ROOT_DIR / "artifacts" / "signature" / "cedar_metadata.json"


class SignatureVerifier:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Signature model not found: {MODEL_PATH}")
        if not METADATA_PATH.exists():
            raise FileNotFoundError(f"Signature metadata not found: {METADATA_PATH}")

        with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
            self.metadata = json.load(metadata_file)

        self.threshold = float(self.metadata["threshold"])
        self.classes = self.metadata["classes"]
        if self.classes.get("0") != "Forged" or self.classes.get("1") != "Genuine":
            raise ValueError("Signature metadata must map 0 to Forged and 1 to Genuine")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Signature threshold must be between 0 and 1")

        self.model = tf.keras.models.load_model(MODEL_PATH)
        expected_input_shape = (None, 128, 256, 1)
        if tuple(self.model.input_shape) != expected_input_shape:
            raise ValueError(
                f"Expected model input {expected_input_shape}, got {self.model.input_shape}"
            )
        if tuple(self.model.output_shape) != (None, 1):
            raise ValueError(
                f"Expected one sigmoid output, got {self.model.output_shape}"
            )

    def predict(self, image_batch: np.ndarray) -> dict:
        image_batch = np.asarray(image_batch, dtype=np.float32)
        if image_batch.shape != (1, 128, 256, 1):
            raise ValueError("Expected a normalized image batch with shape (1, 128, 256, 1)")
        if not np.all(np.isfinite(image_batch)):
            raise ValueError("Image contains invalid pixel values")

        raw_probability = float(np.asarray(self.model.predict(image_batch, verbose=0)).reshape(-1)[0])
        if not np.isfinite(raw_probability) or not 0.0 <= raw_probability <= 1.0:
            raise ValueError("Signature model returned an invalid probability")

        class_index = 1 if raw_probability >= self.threshold else 0
        confidence = raw_probability if class_index == 1 else 1.0 - raw_probability
        return {
            "prediction": self.classes[str(class_index)],
            "confidence_score": round(float(confidence), 4),
            "raw_probability": round(raw_probability, 6),
        }
