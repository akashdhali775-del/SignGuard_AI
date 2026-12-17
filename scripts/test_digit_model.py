import tensorflow as tf
import numpy as np
from pathlib import Path

MODEL_PATH = Path("artifacts/digit/digit_model.keras")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Test inference
sample = np.zeros((1, 28, 28, 1), dtype=np.float32)

prediction = model.predict(sample, verbose=0)

print("Predicted digit:", int(np.argmax(prediction)))
print("Prediction scores:", prediction)