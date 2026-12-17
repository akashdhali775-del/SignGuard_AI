"""Image preprocessing for CEDAR signature verification."""

import cv2
import numpy as np


def preprocess_signature_image(image_bytes: bytes) -> np.ndarray:
    """Decode an upload as grayscale and return a normalized model batch."""
    if not image_bytes:
        raise ValueError("Image is empty")

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Invalid image file")

    image = cv2.resize(image, (256, 128), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return image.reshape(1, 128, 256, 1)
