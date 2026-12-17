from fastapi import APIRouter, File, HTTPException, UploadFile

from src.models.character import CharacterRecognizer
from src.services.character_preprocessing import preprocess_character_image


router = APIRouter(prefix="/api/recognition", tags=["Character Recognition"])
recognizer = CharacterRecognizer()


@router.post("/characters")
async def recognize_character(file: UploadFile = File(...)):
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(
            status_code=415,
            detail="Only PNG and JPEG images are supported",
        )

    image_bytes = await file.read(5 * 1024 * 1024 + 1)
    if not image_bytes or len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image is empty or exceeds the 5 MB limit",
        )

    try:
        image = preprocess_character_image(image_bytes)
        result = recognizer.predict(image)
        return {"status": "success", "result": result}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        await file.close()
