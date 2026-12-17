
from io import BytesIO
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".pdf"
}

MAX_FILE_SIZE = 15 * 1024 * 1024
MAX_PDF_PAGES = 20


def load_document(file_bytes: bytes, filename: str):
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("Maximum file size is 15 MB.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported file format.")

    pages = []

    if extension == ".pdf":
        try:
            document = fitz.open(stream=file_bytes, filetype="pdf")

            if document.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported.")

            if len(document) > MAX_PDF_PAGES:
                raise ValueError("PDF cannot contain more than 20 pages.")

            for page in document:
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    colorspace=fitz.csRGB,
                    alpha=False
                )
                image = Image.frombytes(
                    "RGB",
                    [pix.width, pix.height],
                    pix.samples
                )
                pages.append(image)

            document.close()

        except (fitz.FileDataError, RuntimeError) as error:
            raise ValueError("Invalid or unreadable PDF.") from error

    else:
        try:
            with Image.open(BytesIO(file_bytes)) as image:
                image = ImageOps.exif_transpose(image)
                image.load()

                if getattr(image, "n_frames", 1) > 1:
                    raise ValueError(
                        "Animated images are not supported."
                    )

                pages.append(image.convert("RGB"))

        except (UnidentifiedImageError, OSError) as error:
            raise ValueError("Invalid or unreadable image.") from error

    return pages


def normalize_handwriting(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")

    gray = np.array(image.convert("L"))

    # Improve local contrast while preserving handwriting.
    gray_image = Image.fromarray(gray)
    gray_image = ImageOps.autocontrast(gray_image, cutoff=1)
    gray = np.array(gray_image)

    # Adaptive thresholding handles varying backgrounds.
    import cv2

    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    # Estimate foreground polarity using image borders.
    border = np.concatenate([
        binary[0, :], binary[-1, :],
        binary[:, 0], binary[:, -1]
    ])

    if np.median(border) < 127:
        binary = cv2.bitwise_not(binary)

    return binary
