from __future__ import annotations

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.model_service import ImageCaptioningService

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model weights once when the server starts, not per uploaded image.
    app.state.model_service = ImageCaptioningService(PROJECT_ROOT)
    yield
    app.state.model_service = None


app = FastAPI(
    title="Flickr30k Image Captioning AI",
    description=(
        "ImageNet top-1 classification with ResNet101 and image captioning "
        "with a Flickr30k-trained spatial-attention LSTM."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    model_loaded = getattr(app.state, "model_service", None) is not None
    return {
        "status": "ok" if model_loaded else "not_ready",
        "model_loaded": model_loaded,
        "device": (
            str(app.state.model_service.device) if model_loaded else None
        ),
    }


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)) -> dict[str, object]:
    model_service = getattr(app.state, "model_service", None)
    if model_service is None:
        raise HTTPException(status_code=503, detail="The model is not ready yet.")

    contents = await image.read(MAX_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Please upload an image smaller than 10 MB.",
        )

    try:
        with Image.open(BytesIO(contents)) as opened_image:
            if opened_image.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format. Please use JPG, PNG or WEBP.",
                )
            if opened_image.width * opened_image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large. Please choose a smaller image.",
                )
            opened_image.load()
            converted_image = opened_image.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="The selected file is not a valid image.",
        ) from None

    try:
        predictions = await run_in_threadpool(
            model_service.predict,
            converted_image,
        )
    except Exception as exc:
        # Keep details in the server terminal; return a safe message to the UI.
        print(f"Prediction error: {type(exc).__name__}: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the backend terminal for details.",
        ) from exc

    return {
        "success": True,
        "filename": image.filename or "uploaded image",
        **predictions,
    }
