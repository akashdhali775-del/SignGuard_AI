
import cv2
import numpy as np


def detect_handwriting_lines(binary_image: np.ndarray):
    """
    Detect horizontal handwriting lines.

    Input:
        Binary image with black handwriting
        and white background.

    Output:
        List of line bounding boxes and image crops.
    """

    if binary_image is None or binary_image.size == 0:
        raise ValueError("Invalid processed image.")

    if binary_image.ndim != 2:
        raise ValueError("Expected a grayscale binary image.")

    height, width = binary_image.shape

    # Convert black handwriting into foreground pixels.
    foreground = cv2.threshold(
        binary_image,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )[1]

    # Count handwriting pixels in each horizontal row.
    row_projection = np.sum(foreground > 0, axis=1)

    minimum_pixels = max(3, int(width * 0.001))

    active_rows = row_projection >= minimum_pixels

    # Group nearby active rows into handwriting lines.
    line_groups = []
    start = None
    gap_tolerance = max(3, int(height * 0.003))
    last_active = None

    for y, active in enumerate(active_rows):
        if active:
            if start is None:
                start = y
            last_active = y

        elif start is not None and y - last_active > gap_tolerance:
            line_groups.append((start, last_active + 1))
            start = None
            last_active = None

    if start is not None:
        line_groups.append((start, last_active + 1))

    detected_lines = []

    for y1, y2 in line_groups:
        if y2 - y1 < max(3, int(height * 0.002)):
            continue

        line_crop = foreground[y1:y2, :]

        points = cv2.findNonZero(line_crop)

        if points is None:
            continue

        x, _, box_width, _ = cv2.boundingRect(points)

        # Add padding around the detected handwriting.
        padding = 5

        x1 = max(0, x - padding)
        x2 = min(width, x + box_width + padding)
        top = max(0, y1 - padding)
        bottom = min(height, y2 + padding)

        detected_lines.append({
            "bbox": [x1, top, x2, bottom],
            "image": binary_image[top:bottom, x1:x2]
        })

    return detected_lines
