"""
FastAPI Backend for HEA Multi-Agent Property Prediction System.

Provides:
- REST API endpoints for predictions
- WebSocket for real-time chat
- Static file serving for frontend
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import app_config, llm_config
from src.agents.orchestrator import AgentOrchestrator


# ============================================================================
# Pydantic Models
# ============================================================================

class CompositionInput(BaseModel):
    """Input model for composition."""
    composition: str = Field(..., description="HEA composition (e.g., 'Cu20Fe20Ni20Cr20Co20')")
    processing_method: str = Field(
        default="as_cast", 
        description="Manufacturing method: as_cast, annealed, hot_rolled, cold_rolled, sps, slm"
    )


class ChatMessage(BaseModel):
    """Chat message model."""
    message: str = Field(..., description="User message")


class PredictionResponse(BaseModel):
    """Prediction response model."""
    success: bool
    tensile_strength: Optional[float] = None
    uncertainty: Optional[float] = None
    unit: str = "MPa"
    confidence_interval: Optional[List[float]] = None
    composition: Optional[Dict[str, float]] = None
    key_features: Optional[Dict[str, Any]] = None
    model_contributions: Optional[Dict[str, float]] = None
    processing_method: Optional[str] = None
    explanation: Optional[str] = None
    error: Optional[str] = None


# ============================================================================
# Application Setup
# ============================================================================

# Global orchestrator instance
orchestrator: Optional[AgentOrchestrator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global orchestrator
    
    print("Initializing HEA Multi-Agent System...")
    orchestrator = AgentOrchestrator(llm_provider=llm_config.provider)
    
    try:
        orchestrator.initialize()
        print("System ready!")
    except Exception as e:
        print(f"Warning: Could not fully initialize: {e}")
        print("Some features may be limited.")
    
    yield
    
    print("Shutting down...")


app = FastAPI(
    title="HEA Multi-Agent Property Prediction",
    description="AI-powered multi-agent system for predicting tensile strength of Cu-based High Entropy Alloys",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Serve the main application page."""
    index_path = frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "HEA Multi-Agent API", "status": "running"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "initialized": orchestrator is not None and orchestrator.is_initialized,
        "llm_provider": llm_config.provider
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(input_data: CompositionInput):
    """
    Predict tensile strength for a given HEA composition.
    
    Example composition: "Cu20Fe20Ni20Cr20Co20" or "CuFeNiCrCo" (equiatomic)
    Processing methods: as_cast, annealed, hot_rolled, cold_rolled, sps, slm
    """
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = orchestrator.predict(
            input_data.composition, 
            processing_method=input_data.processing_method
        )
        
        if result.get("success"):
            pred = result["prediction"]
            return PredictionResponse(
                success=True,
                tensile_strength=pred["tensile_strength"],
                uncertainty=pred["uncertainty"],
                confidence_interval=pred.get("confidence_interval"),
                composition=result.get("composition"),
                key_features=result.get("key_features"),
                model_contributions=result.get("model_contributions"),
                processing_method=input_data.processing_method,
                explanation=None
            )
        else:
            return PredictionResponse(
                success=False,
                error=result.get("errors", ["Unknown error"])[0]
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(message: ChatMessage):
    """
    Chat with the HEA assistant.
    
    Can handle both predictions and general questions.
    """
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = orchestrator.process_message(message.message)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history")
async def get_history():
    """Get conversation history."""
    if orchestrator is None:
        return {"history": []}
    
    return {"history": orchestrator.get_conversation_history()}


@app.post("/api/clear")
async def clear_history():
    """Clear conversation history."""
    if orchestrator:
        orchestrator.clear_history()
    return {"status": "cleared"}


@app.get("/api/elements")
async def get_elements():
    """Get available elements and their properties."""
    from src.data.feature_engineering import ELEMENT_DATABASE
    
    elements = {}
    for symbol, props in ELEMENT_DATABASE.items():
        elements[symbol] = {
            "atomic_number": props.atomic_number,
            "atomic_radius": props.atomic_radius,
            "electronegativity": props.electronegativity,
            "valence_electrons": props.valence_electrons,
            "melting_point": props.melting_point
        }
    
    return {"elements": elements}


# ============================================================================
# WebSocket for Real-time Chat
# ============================================================================

class ConnectionManager:
    """Manages WebSocket connections."""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def send_message(self, message: dict, websocket: WebSocket):
        await websocket.send_json(message)


manager = ConnectionManager()


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time chat."""
    await manager.connect(websocket)
    
    try:
        while True:
            data = await websocket.receive_json()
            message = data.get("message", "")
            
            if orchestrator:
                result = orchestrator.process_message(message)
                await manager.send_message(result, websocket)
            else:
                await manager.send_message(
                    {"type": "error", "error": "System not initialized"},
                    websocket
                )
    
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.api.main:app",
        host=app_config.host,
        port=app_config.port,
        reload=app_config.debug
    )
