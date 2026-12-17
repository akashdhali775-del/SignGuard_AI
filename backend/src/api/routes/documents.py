
from fastapi import APIRouter, UploadFile, File, HTTPException
from src.services.handwriting_detector import detect_handwriting_lines

from src.services.document_processor import (
    load_document,
    normalize_handwriting
)

router = APIRouter(
    prefix="/api/documents",
    tags=["Document Processing"]
)


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    try:
        file_bytes = await file.read(15 * 1024 * 1024 + 1)

        if len(file_bytes) > 15 * 1024 * 1024:
            raise ValueError("Maximum file size is 15 MB.")

        pages = load_document(file_bytes, file.filename or "")

        results = []

        for index, page in enumerate(pages):
            processed = normalize_handwriting(page)

            results.append({
                "page": index + 1,
                "width": int(processed.shape[1]),
                "height": int(processed.shape[0]),
                "status": "processed"
            })

        return {
            "status": "success",
            "filename": file.filename,
            "total_pages": len(results),
            "pages": results
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    finally:
        await file.close()


@router.post("/detect-lines")
async def detect_lines(file: UploadFile = File(...)):

    try:
        file_bytes = await file.read(15 * 1024 * 1024 + 1)

        if len(file_bytes) > 15 * 1024 * 1024:
            raise ValueError("Maximum file size is 15 MB.")

        pages = load_document(file_bytes, file.filename or "")

        page_results = []

        for page_number, page in enumerate(pages, start=1):

            processed = normalize_handwriting(page)

            lines = detect_handwriting_lines(processed)

            page_results.append({
                "page": page_number,
                "detected_lines": len(lines),
                "regions": [
                    {
                        "line_number": index + 1,
                        "bounding_box": line["bbox"],
                        "width": int(line["image"].shape[1]),
                        "height": int(line["image"].shape[0])
                    }
                    for index, line in enumerate(lines)
                ]
            })

        return {
            "status": "success",
            "total_pages": len(page_results),
            "pages": page_results
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    finally:
        await file.close()
