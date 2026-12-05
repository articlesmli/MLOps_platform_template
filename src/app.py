from pathlib import Path
import os
import pickle
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel, Field
import mlflow.sklearn

# Define request body schema for financial text sentiment
class FinancialTextInsightInput(BaseModel):
    text: str = Field(..., min_length=3, description="Financial news text, earnings report snippet, or regulatory filing excerpt")

    model_config = {
        "protected_namespaces": ()
    }

LOCAL_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP LOGIC ---
    global model
    mlflow_model_uri = os.getenv("MLFLOW_MODEL_URI", "models:/financial_sentiment_model/Production")
    
    # Option 1: Load from MLflow Model Registry (Primary Governance Path)
    try:
        print(f"Attempting to load model from MLflow Registry URI: {mlflow_model_uri}")
        model = mlflow.sklearn.load_model(mlflow_model_uri)
        print("Model loaded successfully from MLflow registry Production stage!")
    except Exception as e:
        print(f"Failed to load from MLflow Registry ({e}), falling back to local artifact...")

        # Option 2: Fallback to local pickle artifact
        if not LOCAL_MODEL_PATH.exists():
            print(f"Warning: Model artifact not found at {LOCAL_MODEL_PATH}. API will fail predictions until trained.")
        else:
            try:
                with open(LOCAL_MODEL_PATH, "rb") as f:
                    model = pickle.load(f)
                print("Model loaded successfully into serving memory from local pickle path!")
            except Exception as ex:
                print(f"Error loading local model with pickle: {ex}")

    yield  # Runs the application session
    
    # --- SHUTDOWN LOGIC ---
    print("Shutting down financial inference API application...")

app = FastAPI(
    title="Enterprise Financial MLOps Platform - Inference API",
    description="Serves low-latency real-time sentiment predictions for financial news and documents with MLflow model registry control.",
    version="2.0.0",
    lifespan=lifespan
)

@app.get("/")
def health_check(response: Response):
    if model is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "message": "Service degraded: Model artifact not loaded",
            "status": "unhealthy",
            "model_loaded": False,
            "service": "financial-sentiment-mlops-inference"
        }
    return {
        "message": "Welcome to the Enterprise Financial MLOps Inference API",
        "status": "healthy",
        "model_loaded": True,
        "service": "financial-sentiment-mlops-inference"
    }

@app.post("/predict")
def predict(data: FinancialTextInsightInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact not found or not loaded in memory.")
    
    start_time = time.time()
    
    try:
        # Pass raw text payload to the scikit-learn pipeline (TF-IDF vectorizer handles string internally)
        prediction = model.predict([data.text])
        probabilities = model.predict_proba([data.text])[0] if hasattr(model, "predict_proba") else None
        
        latency_ms = (time.time() - start_time) * 1000
        label_map = {0: "Negative / Bearish", 1: "Positive / Bullish"}
        pred_int = int(prediction[0])
        sentiment_name = label_map.get(pred_int, f"Class {pred_int}")
        
        return {
            "text": data.text,
            "prediction_label": pred_int,
            "sentiment": sentiment_name,
            "confidence": float(max(probabilities)) if probabilities is not None else None,
            "latency_ms": round(latency_ms, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")