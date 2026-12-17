import tensorflow as tf
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "artifacts" / "digit" / "digit_model.keras"


class DigitRecognizer:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        self.model = tf.keras.models.load_model(MODEL_PATH)

    def predict(self, image: np.ndarray):
        image = np.asarray(image, dtype=np.float32)

        if image.shape != (28, 28):
            raise ValueError("Expected a 28x28 grayscale image")

        image = image / 255.0
        image = image.reshape(1, 28, 28, 1)

        predictions = self.model.predict(image, verbose=0)[0]

        digit = int(np.argmax(predictions))
        confidence = float(predictions[digit])

        return {
            "predicted_digit": digit,
            "confidence_score": round(confidence, 4)
        }