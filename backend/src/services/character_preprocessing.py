"""Input preprocessing for EMNIST character recognition."""

import cv2
import numpy as np


def preprocess_character_image(image_bytes: bytes) -> np.ndarray:
    """Decode an upload into a direct-layout 28×28 grayscale image.

    The recovered training/evaluation workflow reshaped EMNIST samples
    directly and scaled them by 1/255. This preprocessing therefore does not
    rotate, transpose, flip, threshold, or invert the image.
    """
    if not image_bytes:
        raise ValueError("Image is empty")

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    flags = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(buffer, flags)

    if image is None:
        raise ValueError("Invalid image file")

    if image.shape != (28, 28):
        image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)

    return image
