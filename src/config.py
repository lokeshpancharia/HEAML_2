"""
Configuration module for the HEA Multi-Agent System.
Supports multiple LLM providers: OpenAI GPT-5 and Google Gemini 3 Pro.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Literal, Optional

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


class LLMConfig(BaseModel):
    """Configuration for LLM providers."""
    provider: Literal["openai", "gemini"] = os.getenv("LLM_PROVIDER", "openai")
    
    # OpenAI settings
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5")
    
    # Gemini settings
    google_api_key: Optional[str] = os.getenv("GOOGLE_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3-pro")
    
    # Common settings
    temperature: float = 0.7
    max_tokens: int = 2000


class MLConfig(BaseModel):
    """Configuration for ML models."""
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    
    # Model hyperparameters
    rf_n_estimators: int = 100
    xgb_n_estimators: int = 100
    xgb_max_depth: int = 6
    nn_hidden_layers: list = [64, 32, 16]
    nn_epochs: int = 100
    nn_batch_size: int = 32


class FeatureConfig(BaseModel):
    """Configuration for feature engineering."""
    # Elements to consider for Cu-based HEAs
    elements: list = ["Cu", "Fe", "Ni", "Cr", "Co", "Al", "Ti", "Mn", "V", "Zr"]
    
    # Minimum Cu content for Cu-based HEAs (atomic %)
    min_cu_content: float = 5.0
    
    # Physical properties database (will be populated in feature_engineering.py)
    use_atomic_radius: bool = True
    use_electronegativity: bool = True
    use_vec: bool = True  # Valence Electron Concentration
    use_mixing_enthalpy: bool = True
    use_mixing_entropy: bool = True
    use_atomic_size_mismatch: bool = True


class AppConfig(BaseModel):
    """Application configuration."""
    debug: bool = os.getenv("DEBUG", "true").lower() == "true"
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))


# Global config instances
llm_config = LLMConfig()
ml_config = MLConfig()
feature_config = FeatureConfig()
app_config = AppConfig()
