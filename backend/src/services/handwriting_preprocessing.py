"""Experimental IAM word-image preprocessing for the restored CRNN."""

import cv2
import numpy as np


def preprocess_iam_word_image(image_bytes: bytes) -> np.ndarray:
    """Mirror the experimental evaluator: grayscale, direct 256x64 resize, /255."""
    if not image_bytes:
        raise ValueError("Image is empty")

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Invalid image file")

    image = cv2.resize(image, (256, 64), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    batch = image.reshape(1, 64, 256, 1)
    if not np.all(np.isfinite(batch)):
        raise ValueError("Image preprocessing produced invalid pixel values")
    return batch
