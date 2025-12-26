from pathlib import Path
import io

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .inference import OilSpillDetector

api = FastAPI(title="Oil Spill Detection API", version="1.0.0")

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
model_path = BASE_DIR.parent / "weights" / "oil_spill_best_md_obj.pt"
detector = OilSpillDetector(model_path=str(model_path))


@api.get("/")
async def root():
    return {"message": "Oil Spill Detection API", "status": "running"}


@api.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": detector.is_loaded()}


@api.post("/predict")
async def predict_oil_spill(
    file: UploadFile = File(...),
    wind_speed: float = Form(...),
    wind_direction_deg: float = Form(...),
    user_area_m2: float | None = Form(None),
    return_image: bool = Form(True),
):
    try:
        if not detector.is_loaded():
            raise HTTPException(status_code=500, detail="Model not loaded")

        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")

        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")

        results = detector.predict(
            image=image,
            wind_speed=wind_speed,
            wind_direction_deg=wind_direction_deg,
            user_area_m2=user_area_m2,
            return_image=return_image,
        )

        return JSONResponse(content={"status": "Success", **results})

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
