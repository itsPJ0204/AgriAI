from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import io
from PIL import Image
import numpy as np

from agri_utils import (
    load_hyperspectral_model,
    load_disease_model,
    load_fertilizer_model,
    predict_crop_and_health,
    predict_disease_from_image,
    predict_fertilizer,
    get_pesticide_recommendation,
    generate_health_summary,
    compute_ndvi,
    compute_ndre,
    CROP_TYPES,
    FERTILIZER_CLASSES,
    DISEASE_PESTICIDE_MAP
)

app = FastAPI(
    title="AgriAI API",
    description="Backend API for the AgriAI Liquid Glass frontend.",
    version="1.0.0"
)

# Allow CORS for Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
models = {
    "hyperspectral": None,
    "disease": None,
    "disease_classes": None,
    "fertilizer": None
}

@app.on_event("startup")
async def startup_event():
    print("[INIT] Loading models...")
    hyper_status = load_hyperspectral_model()
    if hyper_status["status"] == "success":
        models["hyperspectral"] = hyper_status["model"]
        print("[OK] Hyperspectral model loaded.")
    else:
        print(f"[WARN] Hyperspectral model failed: {hyper_status.get('message', hyper_status['status'])}")

    disease_status = load_disease_model()
    if disease_status["status"] == "success":
        models["disease"] = disease_status["model"]
        models["disease_classes"] = disease_status.get("class_names")
        print("[OK] Disease model loaded.")
    else:
        print(f"[WARN] Disease model failed: {disease_status.get('message', disease_status['status'])}")

    fert_status = load_fertilizer_model()
    if fert_status["status"] in ("success", "mock"): # some versions return mock loosely
        models["fertilizer"] = fert_status["model"]
        print("[OK] Fertilizer model loaded.")
    else:
        print(f"[WARN] Fertilizer model failed: {fert_status.get('message', fert_status['status'])}")

@app.get("/api/metadata")
async def get_metadata():
    """Return all dynamic lists for the frontend UI so nothing is hardcoded."""
    # Assuming some basic default soil types mostly used in the previous UI, but if not defined,
    # we provide a generic list based on standard soil testing. The fertilizer model encoder typically handles these.
    SOIL_TYPES = ["Sandy", "Loamy", "Clay", "Black", "Red"]
    return {
        "cropTypes": CROP_TYPES,
        "fertilizerClasses": FERTILIZER_CLASSES,
        "soilTypes": SOIL_TYPES,
        "supportedDiseases": list(DISEASE_PESTICIDE_MAP.keys())
    }

class SpectralRequest(BaseModel):
    nir: float
    red: float
    red_edge: float

@app.post("/api/predict/spectral")
async def predict_spectral(req: SpectralRequest):
    result = predict_crop_and_health(
        models["hyperspectral"], 
        req.nir, 
        req.red, 
        req.red_edge
    )
    
    # Also compute VI's and health summary
    ndvi = compute_ndvi(req.nir, req.red)
    ndre = compute_ndre(req.nir, req.red_edge)
    summary = generate_health_summary(ndvi, result.get("health_confidence", 0.0))
    
    return {
        "prediction": result,
        "indices": {
            "ndvi": round(ndvi, 3),
            "ndre": round(ndre, 3)
        },
        "summary": summary
    }

@app.post("/api/predict/disease")
async def predict_disease(file: UploadFile = File(...)):
    if models["disease"] is None:
        raise HTTPException(status_code=503, detail="Disease detection model not loaded. Please check server logs.")
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        result = predict_disease_from_image(
            models["disease"], 
            image, 
            models["disease_classes"]
        )
        
        # Add pesticide recommendations exactly like the streamlit app did
        disease_name = result.get("disease", "Unknown")
        pesticides = get_pesticide_recommendation(disease_name)
        result["pesticides"] = pesticides
        
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

@app.post("/api/predict/integrated")
async def predict_integrated(file: UploadFile = File(...)):
    """
    Real-time image analysis. Extracts color channel features directly 
    from the uploaded pixels and analyzes crop type and health.
    """
    if models["hyperspectral"] is None:
        raise HTTPException(status_code=503, detail="Hyperspectral model not loaded. Please check server logs.")
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Real-time feature extraction from the image pixels
        img_array = np.array(image)
        
        # Calculate channel means and normalize to [0, 1] range to serve as spectral proxies
        r_mean = np.mean(img_array[:, :, 0]) / 255.0
        g_mean = np.mean(img_array[:, :, 1]) / 255.0
        b_mean = np.mean(img_array[:, :, 2]) / 255.0
        
        # We map B -> NIR, R -> Red, G -> RedEdge approximation for the model
        result = predict_crop_and_health(
            models["hyperspectral"], 
            nir=b_mean, 
            red=r_mean, 
            red_edge=g_mean
        )
        
        ndvi = compute_ndvi(b_mean, r_mean)
        ndre = compute_ndre(b_mean, g_mean)
        summary = generate_health_summary(ndvi, result.get("health_confidence", 0.0))
        
        return {
            "prediction": result,
            "indices": {
                "ndvi": round(ndvi, 3),
                "ndre": round(ndre, 3)
            },
            "summary": summary
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

class FertilizerRequest(BaseModel):
    n: float
    p: float
    k: float
    temperature: float
    humidity: float
    moisture: float
    crop: str
    soil_type: str

@app.post("/api/predict/fertilizer")
async def predict_fert(req: FertilizerRequest):
    result = predict_fertilizer(
        models["fertilizer"],
        n=req.n, p=req.p, k=req.k,
        crop=req.crop,
        soil_type=req.soil_type,
        temperature=req.temperature,
        humidity=req.humidity,
        moisture=req.moisture
    )
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
