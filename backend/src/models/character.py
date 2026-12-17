"""Character classifier backed by the trained EMNIST Letters model."""

from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "artifacts" / "character" / "emnist_character_v2.keras"
CLASS_COUNT = 26


class CharacterRecognizer:
    """Load the character model and decode its 26 class scores as A–Z."""

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Character model not found: {MODEL_PATH}")

        self.model = tf.keras.models.load_model(MODEL_PATH)

        if tuple(self.model.input_shape[1:]) != (28, 28, 1):
            raise ValueError(
                f"Expected model input shape (28, 28, 1), got {self.model.input_shape}"
            )
        if self.model.output_shape[-1] != CLASS_COUNT:
            raise ValueError(
                f"Expected {CLASS_COUNT} output classes, got {self.model.output_shape}"
            )

    def predict(self, image: np.ndarray) -> dict:
        """Predict a letter from an 8-bit, 28×28 grayscale image."""
        image = np.asarray(image)
        if image.shape != (28, 28):
            raise ValueError("Expected a 28x28 grayscale image")

        # Matches the recovered training/evaluation convention: direct layout,
        # float32 pixels scaled from [0, 255] to [0, 1].
        batch = image.astype(np.float32) / 255.0
        batch = batch.reshape(1, 28, 28, 1)
        scores = np.asarray(self.model.predict(batch, verbose=0))[0]

        if scores.shape != (CLASS_COUNT,) or not np.all(np.isfinite(scores)):
            raise ValueError("Character model returned invalid class scores")

        class_index = int(np.argmax(scores))
        return {
            "predicted_character": chr(class_index + ord("A")),
            "confidence_score": round(float(scores[class_index]), 4),
        }
