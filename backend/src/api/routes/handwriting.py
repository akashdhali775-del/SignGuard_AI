"""Experimental IAM word-recognition endpoint."""

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.models.handwriting import IAMHandwritingRecognizer
from src.services.handwriting_preprocessing import preprocess_iam_word_image


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/recognition", tags=["IAM Handwriting OCR"])
recognizer = IAMHandwritingRecognizer()
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}


@router.post(
    "/handwriting",
    summary="Recognize one IAM-style handwritten word",
    description=(
        "Experimental IAM CRNN inference. Preprocessing uses grayscale, direct resize "
        "to 256×64, and float32 scaling by 1/255. The original training preprocessing "
        "was not recovered; recognition accuracy has not been production-validated."
    ),
)
async def recognize_handwriting(file: UploadFile = File(...)):
    try:
        if file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="Only PNG and JPEG images are supported")

        image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if not image_bytes or len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="Image is empty or exceeds the 5 MB limit")

        try:
            image_batch = preprocess_iam_word_image(image_bytes)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        try:
            result = recognizer.predict(image_batch)
        except Exception as error:
            logger.exception("IAM handwriting inference failed")
            raise HTTPException(status_code=500, detail="IAM handwriting inference failed") from error

        return {
            "status": "success",
            "result": result,
            "notice": "IAM preprocessing and accuracy are experimental and not production-validated.",
        }
    finally:
        await file.close()
