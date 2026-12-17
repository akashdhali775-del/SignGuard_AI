from fastapi import APIRouter, File, HTTPException, UploadFile

from src.models.signature import SignatureVerifier
from src.services.signature_preprocessing import preprocess_signature_image


router = APIRouter(prefix="/api/recognition", tags=["Signature Verification"])
verifier = SignatureVerifier()


@router.post("/signatures")
async def verify_signature(file: UploadFile = File(...)):
    try:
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

        image_batch = preprocess_signature_image(image_bytes)
        return {"status": "success", "result": verifier.predict(image_batch)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        await file.close()
