"""Basic load-and-predict smoke test for the CEDAR signature model."""

import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from src.models.signature import SignatureVerifier  # noqa: E402
from src.services.signature_preprocessing import (  # noqa: E402
    preprocess_signature_image,
)


def main() -> None:
    # Synthetic strokes exercise preprocessing and inference, not accuracy.
    sample = np.full((128, 256), 255, dtype=np.uint8)
    cv2.line(sample, (35, 85), (90, 55), 0, 3)
    cv2.line(sample, (90, 55), (145, 85), 0, 3)
    cv2.line(sample, (145, 85), (220, 50), 0, 3)
    encoded_ok, encoded = cv2.imencode(".png", sample)
    if not encoded_ok:
        raise RuntimeError("Could not encode smoke-test sample")

    image_batch = preprocess_signature_image(encoded.tobytes())
    verifier = SignatureVerifier()
    result = verifier.predict(image_batch)

    assert image_batch.shape == (1, 128, 256, 1)
    assert image_batch.dtype == np.float32
    assert float(image_batch.min()) >= 0.0 and float(image_batch.max()) <= 1.0
    assert result["prediction"] in {"Genuine", "Forged"}
    assert 0.0 <= result["confidence_score"] <= 1.0
    assert 0.0 <= result["raw_probability"] <= 1.0
    print("Signature model smoke test passed:", result)


if __name__ == "__main__":
    main()
