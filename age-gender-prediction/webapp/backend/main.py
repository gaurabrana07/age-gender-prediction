#!/usr/bin/env python3
"""
FastAPI Backend for Age & Gender Prediction.

This module provides REST API and WebSocket endpoints for
real-time age and gender prediction with Grad-CAM visualization.
"""

import os
import sys
import io
import base64
import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import json

import numpy as np
import cv2
from PIL import Image

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.inference.predictor import AgeGenderPredictor, create_predictor
from src.data.face_alignment import FaceAligner

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ================== Pydantic Models ==================

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    age: float
    gender: str
    gender_id: int
    gender_confidence: float
    age_uncertainty: Optional[float] = None
    gender_probabilities: Optional[Dict[str, float]] = None
    gradcam: Optional[Dict[str, str]] = None
    timestamp: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    device: str
    version: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    images: List[str]  # Base64 encoded images


# ================== Application Setup ==================

app = FastAPI(
    title="Age & Gender Prediction API",
    description="Production-grade API for real-time age and gender prediction using deep learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
predictor: Optional[AgeGenderPredictor] = None

# Active WebSocket connections
active_connections: List[WebSocket] = []


# ================== Lifecycle Events ==================

@app.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    global predictor
    
    logger.info("Starting Age & Gender Prediction API...")
    
    # Check for model checkpoint
    model_path = os.environ.get("MODEL_PATH", None)
    
    if model_path and Path(model_path).exists():
        logger.info(f"Loading model from {model_path}")
    else:
        logger.info("Using default pretrained model")
        model_path = None
    
    # Initialize predictor
    predictor = create_predictor(
        model_path=model_path,
        device=os.environ.get("DEVICE", None),
        use_face_detection=True,
        enable_gradcam=True
    )
    
    logger.info("Model loaded successfully!")
    logger.info(f"Model info: {predictor.get_model_info()}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down API...")
    
    # Close all WebSocket connections
    for connection in active_connections:
        await connection.close()


# ================== Helper Functions ==================

def decode_base64_image(base64_string: str) -> np.ndarray:
    """Decode base64 string to numpy image array."""
    # Remove data URL prefix if present
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    # Decode
    image_bytes = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return np.array(image)


def encode_image_base64(image: np.ndarray) -> str:
    """Encode numpy image to base64 string."""
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)
    
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format='JPEG', quality=85)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


# ================== REST Endpoints ==================

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with health status."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        device=predictor.device if predictor else "unknown",
        version="1.0.0"
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        device=predictor.device if predictor else "unknown",
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    include_gradcam: bool = False
):
    """
    Predict age and gender from uploaded image.
    
    - **file**: Image file (JPEG, PNG)
    - **include_gradcam**: Include Grad-CAM visualization
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    import time
    start_time = time.time()
    
    try:
        # Read and decode image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        image_array = np.array(image)
        
        # Make prediction
        result = predictor.predict(
            image_array,
            return_confidence=True,
            return_gradcam=include_gradcam
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return PredictionResponse(
            age=result['age'],
            gender=result['gender'],
            gender_id=result['gender_id'],
            gender_confidence=result['gender_confidence'],
            age_uncertainty=result.get('age_uncertainty'),
            gender_probabilities=result.get('gender_probabilities'),
            gradcam=result.get('gradcam'),
            timestamp=datetime.utcnow().isoformat(),
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/base64", response_model=PredictionResponse)
async def predict_base64(
    image_data: Dict[str, str],
    include_gradcam: bool = False
):
    """
    Predict age and gender from base64 encoded image.
    
    - **image_data**: JSON with "image" key containing base64 string
    - **include_gradcam**: Include Grad-CAM visualization
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    import time
    start_time = time.time()
    
    try:
        # Decode image
        image_array = decode_base64_image(image_data["image"])
        
        # Make prediction
        result = predictor.predict(
            image_array,
            return_confidence=True,
            return_gradcam=include_gradcam
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return PredictionResponse(
            age=result['age'],
            gender=result['gender'],
            gender_id=result['gender_id'],
            gender_confidence=result['gender_confidence'],
            age_uncertainty=result.get('age_uncertainty'),
            gender_probabilities=result.get('gender_probabilities'),
            gradcam=result.get('gradcam'),
            timestamp=datetime.utcnow().isoformat(),
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction for multiple images.
    
    - **images**: List of base64 encoded images
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    import time
    start_time = time.time()
    
    try:
        # Decode all images
        images = [decode_base64_image(img) for img in request.images]
        
        # Make predictions
        results = predictor.predict_batch(images)
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            "predictions": results,
            "count": len(results),
            "processing_time_ms": round(processing_time, 2),
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
async def get_model_info():
    """Get model information."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return predictor.get_model_info()


# ================== WebSocket Endpoint ==================

@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    """
    WebSocket endpoint for real-time prediction.
    
    Receives base64 encoded frames and returns predictions.
    """
    await websocket.accept()
    active_connections.append(websocket)
    
    logger.info(f"WebSocket connected. Active connections: {len(active_connections)}")
    
    try:
        while True:
            # Receive frame data
            data = await websocket.receive_text()
            
            try:
                # Parse message
                message = json.loads(data)
                
                if message.get("type") == "frame":
                    import time
                    start_time = time.time()
                    
                    # Decode and predict
                    image = decode_base64_image(message["data"])
                    
                    result = predictor.predict(
                        image,
                        return_confidence=True,
                        return_gradcam=message.get("include_gradcam", False)
                    )
                    
                    processing_time = (time.time() - start_time) * 1000
                    
                    # Send response
                    response = {
                        "type": "prediction",
                        "data": {
                            **result,
                            "processing_time_ms": round(processing_time, 2),
                            "timestamp": datetime.utcnow().isoformat()
                        }
                    }
                    
                    await websocket.send_text(json.dumps(response))
                
                elif message.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                    
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON"
                }))
            except Exception as e:
                logger.error(f"WebSocket prediction error: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": str(e)
                }))
                
    except WebSocketDisconnect:
        active_connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Active connections: {len(active_connections)}")


# ================== Main Entry Point ==================

def main():
    """Run the FastAPI server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Age-Gender Prediction API")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to use (cuda/cpu)")
    parser.add_argument("--reload", action="store_true",
                        help="Enable auto-reload for development")
    
    args = parser.parse_args()
    
    # Set environment variables
    if args.model:
        os.environ["MODEL_PATH"] = args.model
    if args.device:
        os.environ["DEVICE"] = args.device
    
    # Run server
    uvicorn.run(
        "main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


if __name__ == "__main__":
    main()
