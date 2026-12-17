
"""Application entry point for the SignGuard AI backend."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.core.config import settings
from src.api.routes.digit import router as digit_router
from src.api.routes.character import router as character_router
from src.api.routes.signatures import router as signature_router
from src.api.routes.documents import router as document_router
from src.api.routes.handwriting import router as handwriting_router

app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0"
)

# The standalone frontend uses port 5500 while the API uses port 8000.
# Allow only the two local development origins required by this project.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# Register API routes
app.include_router(digit_router)
app.include_router(character_router)
app.include_router(signature_router)
app.include_router(document_router)
app.include_router(handwriting_router)


@app.get("/")
def root():
    return {
        "message": "SignGuard AI API is running"
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy"
    }
