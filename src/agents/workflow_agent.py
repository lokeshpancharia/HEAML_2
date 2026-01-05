"""
Workflow Agent for HEA Property Prediction.

Orchestrates the prediction pipeline:
1. Parse user input (composition)
2. Validate composition
3. Calculate features
4. Route to ensemble agent for prediction
5. Compile and return results
"""

import json
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field, asdict
from enum import Enum
from datetime import datetime


class WorkflowStep(str, Enum):
    """Workflow execution steps."""
    PARSE_INPUT = "parse_input"
    VALIDATE = "validate"
    FEATURE_ENGINEERING = "feature_engineering"
    PREDICT = "predict"
    COMPILE_RESULTS = "compile_results"
    ERROR = "error"


@dataclass
class WorkflowState:
    """State object tracking workflow execution."""
    step: WorkflowStep = WorkflowStep.PARSE_INPUT
    composition: Dict[str, float] = field(default_factory=dict)
    processing_method: str = "as_cast"
    features: Dict[str, float] = field(default_factory=dict)
    prediction: Optional[float] = None
    uncertainty: Optional[float] = None
    model_contributions: Dict[str, float] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


class WorkflowAgent:
    """
    Agent that orchestrates the HEA prediction workflow.
    
    Manages the flow of data through the prediction pipeline,
    handling validation, feature engineering, and result compilation.
    """
    
    def __init__(self, feature_engineer=None, preprocessor=None, ensemble=None):
        """
        Initialize workflow agent.
        
        Args:
            feature_engineer: FeatureEngineer instance
            preprocessor: DataPreprocessor instance
            ensemble: EnsemblePredictor instance
        """
        self.feature_engineer = feature_engineer
        self.preprocessor = preprocessor
        self.ensemble = ensemble
        self.state: Optional[WorkflowState] = None
    
    def set_components(self, feature_engineer=None, preprocessor=None, ensemble=None):
        """Set or update workflow components."""
        if feature_engineer:
            self.feature_engineer = feature_engineer
        if preprocessor:
            self.preprocessor = preprocessor
        if ensemble:
            self.ensemble = ensemble
    
    def _log(self, message: str):
        """Add log message to state."""
        if self.state:
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.state.logs.append(f"[{timestamp}] {message}")
    
    def parse_input(self, user_input: str) -> Dict[str, float]:
        """
        Parse user input to composition dictionary.
        
        Supports formats:
        - "Cu20Fe20Ni20Cr20Co20" (percentages)
        - "Cu0.2Fe0.2Ni0.2Cr0.2Co0.2" (fractions)
        - {"Cu": 0.2, "Fe": 0.2, ...} (dict)
        - "Cu: 20%, Fe: 20%, ..." (verbose)
        """
        self._log(f"Parsing input: {user_input[:50]}...")
        
        # If already a dict
        if isinstance(user_input, dict):
            return user_input
        
        # Try JSON parse
        try:
            parsed = json.loads(user_input)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
        
        # Use feature engineer's parser
        if self.feature_engineer:
            return self.feature_engineer.composition_from_formula(user_input)
        
        raise ValueError(f"Could not parse composition from: {user_input}")
    
    def validate_composition(self, composition: Dict[str, float]) -> tuple:
        """
        Validate HEA composition.
        
        Returns:
            Tuple of (is_valid, message)
        """
        self._log("Validating composition...")
        
        if self.preprocessor:
            return self.preprocessor.validate_composition(composition)
        
        # Basic validation
        total = sum(composition.values())
        if not (0.95 <= total <= 1.05):
            return False, f"Composition must sum to ~1.0, got {total:.3f}"
        
        if "Cu" not in composition:
            return False, "Cu-based HEA requires Cu element"
        
        n_elements = len([v for v in composition.values() if v > 0.01])
        if n_elements < 4:
            return False, f"HEA requires at least 4 elements, got {n_elements}"
        
        return True, "Valid composition"
    
    def calculate_features(self, composition: Dict[str, float]) -> Dict[str, float]:
        """Calculate features from composition."""
        self._log("Calculating thermodynamic features...")
        
        if not self.feature_engineer:
            raise RuntimeError("Feature engineer not set")
        
        return self.feature_engineer.calculate_all_features(composition)
    
    def predict(self, features: Dict[str, float]) -> tuple:
        """
        Make prediction using ensemble.
        
        Returns:
            Tuple of (prediction, uncertainty, model_contributions)
        """
        self._log("Running ensemble prediction...")
        
        if not self.ensemble or not self.preprocessor:
            raise RuntimeError("Ensemble or preprocessor not set")
        
        import numpy as np
        import pandas as pd
        
        # Convert features to array
        feature_df = pd.DataFrame([features])
        
        # Ensure all required features are present
        import joblib
        from src.config import MODELS_DIR
        
        # Load correct feature order
        feature_names_path = MODELS_DIR / "feature_names.joblib"
        if feature_names_path.exists():
            feature_names = joblib.load(feature_names_path)
            
            # Update preprocessor features names if needed
            if self.preprocessor:
                self.preprocessor.feature_names = feature_names
            
            # Add missing columns with 0.0
            for col in feature_names:
                if col not in feature_df.columns:
                    feature_df[col] = 0.0
            
            # Reorder columns to match training data
            feature_df = feature_df.reindex(columns=feature_names)
            
        feature_array = self.preprocessor.transform(feature_df)
        
        # Feature selection removed for R2 optimization
        # (We use all features now)
        
        # Get prediction with uncertainty
        prediction, uncertainty = self.ensemble.predict_with_uncertainty(feature_array)
        
        # Check for log-target transformation
        log_target_path = MODELS_DIR / "log_target.joblib"
        if log_target_path.exists() and joblib.load(log_target_path):
            import numpy as np
            # Inverse transform from log1p space
            
            # For uncertainty, transform bounds
            lower_log = prediction - uncertainty
            upper_log = prediction + uncertainty
            
            lower_lin = np.expm1(lower_log)
            upper_lin = np.expm1(upper_log)
            prediction_lin = np.expm1(prediction)
            
            prediction = prediction_lin
            uncertainty = (upper_lin - lower_lin) / 2
        
        # Get individual model contributions
        contributions = self.ensemble.get_model_contributions(feature_array)
        contributions = {k: float(v[0]) for k, v in contributions.items()}
        
        return float(prediction[0]), float(uncertainty[0]), contributions
    
    def run(self, user_input: str, processing_method: str = "as_cast") -> Dict[str, Any]:
        """
        Execute full prediction workflow.
        
        Args:
            user_input: User's composition input
            processing_method: Manufacturing method (as_cast, annealed, hot_rolled, cold_rolled, sps, slm)
        
        Returns:
            Dictionary with prediction results and metadata
        """
        # Initialize state
        self.state = WorkflowState()
        self.state.start_time = datetime.now()
        self.state.processing_method = processing_method
        
        try:
            # Step 1: Parse input
            self.state.step = WorkflowStep.PARSE_INPUT
            self.state.composition = self.parse_input(user_input)
            
            # Step 2: Validate
            self.state.step = WorkflowStep.VALIDATE
            is_valid, message = self.validate_composition(self.state.composition)
            if not is_valid:
                self.state.errors.append(message)
                self.state.step = WorkflowStep.ERROR
                self._log(f"Validation failed: {message}")
                return self._compile_error_result()
            
            # Step 3: Feature engineering
            self.state.step = WorkflowStep.FEATURE_ENGINEERING
            self.state.features = self.calculate_features(self.state.composition)
            
            # Add processing method one-hot encoding to features
            processing_methods = ["as_cast", "annealed", "hot_rolled", "cold_rolled", "sps", "slm"]
            for pm in processing_methods:
                self.state.features[f"proc_{pm}"] = 1.0 if pm == processing_method else 0.0
            
            # Step 4: Prediction
            self.state.step = WorkflowStep.PREDICT
            pred, unc, contrib = self.predict(self.state.features)
            self.state.prediction = pred
            self.state.uncertainty = unc
            self.state.model_contributions = contrib
            
            # Step 5: Compile results
            self.state.step = WorkflowStep.COMPILE_RESULTS
            self.state.end_time = datetime.now()
            
            return self._compile_result()
            
        except Exception as e:
            self.state.errors.append(str(e))
            self.state.step = WorkflowStep.ERROR
            self._log(f"Error: {str(e)}")
            return self._compile_error_result()
    
    def _compile_result(self) -> Dict[str, Any]:
        """Compile successful result."""
        duration = (self.state.end_time - self.state.start_time).total_seconds()
        
        return {
            "success": True,
            "composition": self.state.composition,
            "prediction": {
                "tensile_strength": round(self.state.prediction, 2),
                "uncertainty": round(self.state.uncertainty, 2),
                "unit": "MPa",
                "confidence_interval": [
                    round(self.state.prediction - 2 * self.state.uncertainty, 2),
                    round(self.state.prediction + 2 * self.state.uncertainty, 2)
                ]
            },
            "model_contributions": self.state.model_contributions,
            "key_features": self._extract_key_features(),
            "metadata": {
                "duration_seconds": round(duration, 3),
                "n_elements": len([v for v in self.state.composition.values() if v > 0.01]),
                "logs": self.state.logs
            }
        }
    
    def _compile_error_result(self) -> Dict[str, Any]:
        """Compile error result."""
        return {
            "success": False,
            "errors": self.state.errors,
            "step": self.state.step.value,
            "logs": self.state.logs
        }
    
    def _extract_key_features(self) -> Dict[str, Any]:
        """Extract key features for explanation."""
        f = self.state.features
        
        # Phase prediction based on VEC
        vec = f.get("VEC", 0)
        if vec < 6.87:
            phase = "BCC (Body-Centered Cubic)"
        elif vec > 8.0:
            phase = "FCC (Face-Centered Cubic)"
        else:
            phase = "Mixed BCC+FCC"
        
        return {
            "VEC": round(f.get("VEC", 0), 3),
            "atomic_size_mismatch": round(f.get("delta", 0), 3),
            "mixing_enthalpy": round(f.get("delta_H_mix", 0), 3),
            "mixing_entropy": round(f.get("delta_S_mix", 0), 3),
            "predicted_phase": phase,
            "avg_melting_point_K": round(f.get("T_m_avg", 0), 1)
        }
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """Get current workflow status."""
        if not self.state:
            return {"status": "idle"}
        
        return {
            "status": self.state.step.value,
            "errors": self.state.errors,
            "logs": self.state.logs
        }
