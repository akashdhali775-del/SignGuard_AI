"""Basic load-and-predict smoke test for the character model."""

import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.models.character import CharacterRecognizer  # noqa: E402  # pyright: ignore[reportMissingImports]
from src.services.character_preprocessing import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    preprocess_character_image,
)


def main() -> None:
    # Synthetic upright glyph input exercises decode, preprocessing, loading,
    # and prediction only; it is not an accuracy evaluation.
    sample = np.zeros((28, 28), dtype=np.uint8)
    cv2.line(sample, (7, 5), (7, 22), 255, 3)
    cv2.line(sample, (7, 22), (21, 22), 255, 3)
    success, encoded = cv2.imencode(".png", sample)
    if not success:
        raise RuntimeError("Could not encode smoke-test sample")

    processed = preprocess_character_image(encoded.tobytes())
    recognizer = CharacterRecognizer()
    result = recognizer.predict(processed)

    assert processed.shape == (28, 28)
    assert result["predicted_character"] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert 0.0 <= result["confidence_score"] <= 1.0
    print("Character model smoke test passed:", result)


if __name__ == "__main__":
    main()
