import cv2
import numpy as np


def preprocess_digit_image(image_bytes: bytes) -> np.ndarray:

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Invalid image file")

    # Remove noise
    image = cv2.GaussianBlur(image, (3, 3), 0)

    # Convert to binary
    _, image = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Resize
    image = cv2.resize(image, (28, 28))

    return image