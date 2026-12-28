import io 
import json
from pathlib import Path
import keras 
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

app = FastAPI(title="Plant Leaf Disease Triage API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://plant-leaf-disease-triage-frontend.vercel.app",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "plant_disease_mobilenetv2.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"
CONFIDENCE_THRESHOLD = 0.70

model = keras.models.load_model(MODEL_PATH)

with open (CLASSES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

    def preprocess_image(image_bytes: bytes) -> np.ndarray:
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except UnidentifiedImageError:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

        img = img.resize((224, 224), Image.Resampling.BILINEAR)
        img_array = np.array(img, dtype=np.float32)
        return np.expand_dims(img_array, axis=0)

@app.get("/")
def root():
    return {
        "message": "Plant Leaf Disease Triage API is running",
        "health": "/health",
        "docs": "/docs",
        "predict": "POST /predict",
    }

@app.get("/health")
def health_check():
    return {"status": "OK", "num_classes": len(class_names)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    image_bytes = await file.read()
    input_batch = preprocess_image(image_bytes)

    probs = model.predict(input_batch, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:3]

    top_3 = [
        {
            "class_name": class_names[int(i)],
            "confidence": round(float(probs[i]), 4),
        }
        for i in top_indices
    ]

    best = top_3[0]
    if best["confidence"] < CONFIDENCE_THRESHOLD:
        triage_status = "uncertain_retake_photo"
    elif "healthy" in best["class_name"].lower():
        triage_status = "healthy"
    else:
        triage_status = "disease_detected"

    return {
        "prediction": best["class_name"],
        "confidence": best["confidence"],
        "triage_status": triage_status,
        "top_3": top_3,
    }
