from fastapi import APIRouter, UploadFile, File, HTTPException

from src.models.digit import DigitRecognizer
from src.services.preprocessing import preprocess_digit_image

router = APIRouter(prefix="/api/recognition", tags=["Digit Recognition"])

recognizer = DigitRecognizer()


@router.post("/digits")
async def recognize_digit(file: UploadFile = File(...)):

    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(
            status_code=415,
            detail="Only PNG and JPEG images are supported"
        )

    image_bytes = await file.read()

    if not image_bytes or len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image is empty or exceeds the 5 MB limit"
        )

    try:
        processed_image = preprocess_digit_image(image_bytes)
        result = recognizer.predict(processed_image)

        return {
            "status": "success",
            "result": result
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))