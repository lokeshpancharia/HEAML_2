"""
Ensemble Predictor for HEA Property Prediction.

Combines multiple ML models using:
- Stacking ensemble with meta-learner
- Weighted averaging based on validation performance
- Uncertainty quantification via prediction variance
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from sklearn.model_selection import cross_val_predict
from sklearn.linear_model import Ridge
import joblib

from .models import ModelFactory, BaseModel


class EnsemblePredictor:
    """
    Ensemble predictor combining multiple ML models.
    
    Supports two ensemble strategies:
    1. Weighted Average: Weights based on CV performance
    2. Stacking: Meta-learner trained on base model predictions
    """
    
    def __init__(
        self,
        model_types: Optional[List[str]] = None,
        strategy: str = "stacking",
        random_state: int = 42
    ):
        """
        Initialize ensemble predictor.
        
        Args:
            model_types: List of model types to include
            strategy: Ensemble strategy ("weighted" or "stacking")
            random_state: Random seed
        """
        self.model_types = model_types or [
            "random_forest", "xgboost", "gradient_boosting", "svr", "neural_network"
        ]
        self.strategy = strategy
        self.random_state = random_state
        
        self.base_models: Dict[str, BaseModel] = {}
        self.model_weights: Dict[str, float] = {}
        self.meta_learner: Optional[Ridge] = None
        self.is_trained: bool = False
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize base models."""
        for model_type in self.model_types:
            try:
                self.base_models[model_type] = ModelFactory.create(
                    model_type, self.random_state
                ).build()
            except ImportError as e:
                print(f"Skipping {model_type}: {e}")
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5
    ) -> "EnsemblePredictor":
        """
        Train the ensemble.
        
        Args:
            X: Training features
            y: Training targets
            cv_folds: Number of cross-validation folds
        
        Returns:
            Trained ensemble
        """
        # Train base models and get CV predictions
        cv_predictions = {}
        cv_scores = {}
        
        for name, model in self.base_models.items():
            print(f"Training {name}...")
            
            # Get cross-validated predictions for stacking
            try:
                cv_pred = cross_val_predict(
                    model.model, X, y, cv=cv_folds
                )
                cv_predictions[name] = cv_pred
                
                # Calculate CV score (R²)
                ss_res = np.sum((y - cv_pred) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                cv_scores[name] = 1 - (ss_res / ss_tot)
                
            except Exception as e:
                print(f"Error in {name}: {e}")
                continue
            
            # Train final model on full data
            model.train(X, y)
        
        # Calculate weights based on CV scores
        total_score = sum(max(0, s) for s in cv_scores.values())
        if total_score > 0:
            self.model_weights = {
                name: max(0, score) / total_score
                for name, score in cv_scores.items()
            }
        else:
            # Fallback to equal weights
            n_models = len(cv_scores)
            self.model_weights = {name: 1/n_models for name in cv_scores}
        
        print(f"Model weights: {self.model_weights}")
        
        # Train meta-learner for stacking
        if self.strategy == "stacking" and len(cv_predictions) > 1:
            meta_features = np.column_stack(list(cv_predictions.values()))
            self.meta_learner = Ridge(alpha=1.0)
            self.meta_learner.fit(meta_features, y)
        
        self.is_trained = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make ensemble predictions.
        
        Args:
            X: Feature matrix
        
        Returns:
            Predicted values
        """
        if not self.is_trained:
            raise RuntimeError("Ensemble must be trained before prediction")
        
        # Get predictions from all base models
        predictions = {}
        for name, model in self.base_models.items():
            if model.is_trained:
                predictions[name] = model.predict(X)
        
        if len(predictions) == 0:
            raise RuntimeError("No trained models available")
        
        # Combine predictions
        if self.strategy == "stacking" and self.meta_learner is not None:
            meta_features = np.column_stack(list(predictions.values()))
            return self.meta_learner.predict(meta_features)
        else:
            # Weighted average
            result = np.zeros(X.shape[0])
            for name, pred in predictions.items():
                weight = self.model_weights.get(name, 0)
                result += weight * pred
            return result
    
    def predict_with_uncertainty(
        self,
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with uncertainty estimates.
        
        Args:
            X: Feature matrix
        
        Returns:
            Tuple of (predictions, uncertainties)
        """
        if not self.is_trained:
            raise RuntimeError("Ensemble must be trained before prediction")
        
        # Get predictions from all base models
        all_predictions = []
        for name, model in self.base_models.items():
            if model.is_trained:
                all_predictions.append(model.predict(X))
        
        if len(all_predictions) == 0:
            raise RuntimeError("No trained models available")
        
        predictions_array = np.array(all_predictions)
        
        # Mean prediction
        mean_pred = np.mean(predictions_array, axis=0)
        
        # Uncertainty as standard deviation across models
        uncertainty = np.std(predictions_array, axis=0)
        
        return mean_pred, uncertainty
    
    def get_model_contributions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Get individual model predictions for analysis."""
        contributions = {}
        for name, model in self.base_models.items():
            if model.is_trained:
                contributions[name] = model.predict(X)
        return contributions
    
    def get_feature_importances(self) -> Dict[str, np.ndarray]:
        """Get feature importances from base models that support it."""
        importances = {}
        for name, model in self.base_models.items():
            if model.feature_importances_ is not None:
                importances[name] = model.feature_importances_
        return importances
    
    def save(self, path: Path):
        """Save ensemble to directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save base models
        for name, model in self.base_models.items():
            model.save(path / f"{name}.joblib")
        
        # Save meta-learner
        if self.meta_learner is not None:
            joblib.dump(self.meta_learner, path / "meta_learner.joblib")
        
        # Save weights
        joblib.dump(self.model_weights, path / "weights.joblib")
        
        print(f"Ensemble saved to {path}")
    
    def load(self, path: Path):
        """Load ensemble from directory."""
        path = Path(path)
        
        # Load base models
        for name in self.model_types:
            model_path = path / f"{name}.joblib"
            if model_path.exists():
                self.base_models[name] = ModelFactory.create(name, self.random_state).build()
                self.base_models[name].load(model_path)
        
        # Load meta-learner
        meta_path = path / "meta_learner.joblib"
        if meta_path.exists():
            self.meta_learner = joblib.load(meta_path)
        
        # Load weights
        weights_path = path / "weights.joblib"
        if weights_path.exists():
            self.model_weights = joblib.load(weights_path)
        
        self.is_trained = True
        print(f"Ensemble loaded from {path}")
