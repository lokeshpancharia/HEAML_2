"""
Agent Orchestrator for HEA Property Prediction.

Coordinates all agents:
- ConversationalAgent: Natural language interface
- WorkflowAgent: Prediction pipeline orchestration
- EnsembleAgent: ML model management

Routes user requests to appropriate agents and manages the flow.
"""

from typing import Dict, Any, Optional
from pathlib import Path

from .conversational_agent import ConversationalAgent
from .workflow_agent import WorkflowAgent
from .ensemble_agent import EnsembleAgent


class AgentOrchestrator:
    """
    Master orchestrator coordinating all agents.
    
    Handles:
    - Agent initialization and configuration
    - Request routing
    - Context management between agents
    """
    
    def __init__(
        self,
        llm_provider: str = "openai",
        models_dir: Optional[Path] = None
    ):
        """
        Initialize orchestrator with all agents.
        
        Args:
            llm_provider: LLM provider for conversational agent
            models_dir: Directory containing trained models
        """
        self.llm_provider = llm_provider
        self.models_dir = models_dir
        
        # Initialize agents
        self.conversational_agent = ConversationalAgent(provider=llm_provider)
        self.workflow_agent = WorkflowAgent()
        self.ensemble_agent = EnsembleAgent()
        
        # Track state
        self.is_initialized = False
        self.last_prediction: Optional[Dict] = None
    
    def initialize(self):
        """Initialize agents with required components."""
        from src.data.feature_engineering import FeatureEngineer
        from src.data.preprocessing import DataPreprocessor
        from src.ml.ensemble import EnsemblePredictor
        from src.config import MODELS_DIR, DATA_DIR
        
        models_dir = self.models_dir or MODELS_DIR
        
        # Initialize components
        feature_engineer = FeatureEngineer()
        
        # Load preprocessor
        preprocessor = DataPreprocessor()
        scaler_path = models_dir / "scaler.joblib"
        if scaler_path.exists():
            preprocessor.load_scaler(scaler_path)
            # Need to set feature names
            import pandas as pd
            data_path = DATA_DIR / "hea_data.csv"
            if data_path.exists():
                df = pd.read_csv(data_path)
                preprocessor.prepare_features_target(df)
        
        # Load ensemble
        ensemble = EnsemblePredictor()
        ensemble_path = models_dir / "ensemble"
        if ensemble_path.exists():
            ensemble.load(ensemble_path)
        
        # Configure agents
        self.workflow_agent.set_components(
            feature_engineer=feature_engineer,
            preprocessor=preprocessor,
            ensemble=ensemble
        )
        self.ensemble_agent.set_ensemble(ensemble)
        
        self.is_initialized = True
        print("Agent orchestrator initialized successfully!")
    
    def process_message(self, message: str) -> Dict[str, Any]:
        """
        Process a user message through the agent system.
        
        Routes to appropriate agent(s) based on message intent.
        
        Args:
            message: User message
        
        Returns:
            Response dictionary with results
        """
        if not self.is_initialized:
            self.initialize()
        
        # Check if this is a prediction request
        if self.conversational_agent.is_prediction_request(message):
            return self._handle_prediction_request(message)
        else:
            return self._handle_conversation(message)
    
    def _handle_prediction_request(self, message: str) -> Dict[str, Any]:
        """Handle a prediction request."""
        # Extract composition
        composition = self.conversational_agent.extract_composition(message)
        
        if not composition:
            # Try to parse the whole message
            composition = message
        
        # Run workflow
        result = self.workflow_agent.run(composition)
        
        if result.get("success"):
            # Store for context
            self.last_prediction = result
            
            # Get explanation from ensemble agent
            # (Would need actual features for this)
            
            # Generate conversational response
            response = self.conversational_agent.chat(
                f"Please explain the prediction result for {composition}",
                context=result
            )
            
            return {
                "type": "prediction",
                "success": True,
                "prediction": result["prediction"],
                "composition": result["composition"],
                "key_features": result.get("key_features", {}),
                "model_contributions": result.get("model_contributions", {}),
                "explanation": response,
                "metadata": result.get("metadata", {})
            }
        else:
            # Handle error
            error_msg = result.get("errors", ["Unknown error"])[0]
            response = self.conversational_agent.chat(
                f"The prediction failed with error: {error_msg}. Can you help?",
                context=None
            )
            
            return {
                "type": "error",
                "success": False,
                "error": error_msg,
                "suggestion": response
            }
    
    def _handle_conversation(self, message: str) -> Dict[str, Any]:
        """Handle a conversational message."""
        # Check if we have context from previous prediction
        context = self.last_prediction if self.last_prediction else None
        
        # Get response from conversational agent
        response = self.conversational_agent.chat(message, context=context)
        
        return {
            "type": "conversation",
            "success": True,
            "response": response
        }
    
    def predict(self, composition: str, processing_method: str = "as_cast") -> Dict[str, Any]:
        """
        Direct prediction without conversation.
        
        Args:
            composition: Composition string (e.g., "Cu20Fe20Ni20Cr20Co20")
            processing_method: Manufacturing method (as_cast, annealed, hot_rolled, cold_rolled, sps, slm)
        
        Returns:
            Prediction result
        """
        if not self.is_initialized:
            self.initialize()
        
        result = self.workflow_agent.run(composition, processing_method=processing_method)
        self.last_prediction = result if result.get("success") else None
        return result
    
    def chat(self, message: str) -> str:
        """
        Simple chat interface.
        
        Args:
            message: User message
        
        Returns:
            Assistant response text
        """
        result = self.process_message(message)
        
        if result.get("type") == "prediction":
            pred = result.get("prediction", {})
            return (
                f"**Prediction Result**\n\n"
                f"Tensile Strength: {pred.get('tensile_strength', 'N/A')} MPa\n"
                f"Uncertainty: ±{pred.get('uncertainty', 'N/A')} MPa\n\n"
                f"{result.get('explanation', '')}"
            )
        elif result.get("type") == "error":
            return f"Error: {result.get('error', 'Unknown')}\n\n{result.get('suggestion', '')}"
        else:
            return result.get("response", "I'm not sure how to help with that.")
    
    def get_conversation_history(self) -> list:
        """Get conversation history."""
        return self.conversational_agent.get_history()
    
    def clear_history(self):
        """Clear conversation history and prediction context."""
        self.conversational_agent.clear_history()
        self.last_prediction = None
