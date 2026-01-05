"""
Machine Learning Models for HEA Property Prediction.

Implements multiple regression models:
- Random Forest Regressor
- XGBoost Regressor
- Support Vector Regressor (SVR)
- Neural Network (MLP)

All models follow a consistent interface for training and prediction.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.base import BaseEstimator

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


class BaseModel(ABC):
    """Abstract base class for ML models."""
    
    def __init__(self, name: str, random_state: int = 42):
        self.name = name
        self.random_state = random_state
        self.model: Optional[BaseEstimator] = None
        self.is_trained: bool = False
        self.feature_importances_: Optional[np.ndarray] = None
    
    @abstractmethod
    def build(self, **kwargs) -> "BaseModel":
        """Build the model with given hyperparameters."""
        pass
    
    def train(self, X: np.ndarray, y: np.ndarray) -> "BaseModel":
        """Train the model."""
        if self.model is None:
            self.build()
        self.model.fit(X, y)
        self.is_trained = True
        self._extract_feature_importances()
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise RuntimeError(f"{self.name} must be trained before prediction")
        return self.model.predict(X)
    
    def _extract_feature_importances(self):
        """Extract feature importances if available."""
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importances_ = self.model.feature_importances_
    
    def save(self, path: Path):
        """Save model to file."""
        joblib.dump(self.model, path)
    
    def load(self, path: Path):
        """Load model from file."""
        self.model = joblib.load(path)
        self.is_trained = True


class RandomForestModel(BaseModel):
    """Random Forest Regressor for HEA property prediction."""
    
    def __init__(self, random_state: int = 42):
        super().__init__("RandomForest", random_state)
    
    def build(
        self,
        n_estimators: int = 600,
        max_depth: Optional[int] = 25,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: str = "sqrt",
        **kwargs
    ) -> "RandomForestModel":
        """Build Random Forest model with optimized hyperparameters."""
        self.model = RandomForestRegressor(
            n_estimators=600,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=self.random_state,
            n_jobs=-1,
            oob_score=True,
            bootstrap=True
        )
        return self


class XGBoostModel(BaseModel):
    """XGBoost Regressor for HEA property prediction."""
    
    def __init__(self, random_state: int = 42):
        super().__init__("XGBoost", random_state)
        if not HAS_XGBOOST:
            raise ImportError("XGBoost is not installed")
    
    def build(
        self,
        n_estimators: int = 2000,
        max_depth: int = 10,
        learning_rate: float = 0.01,
        subsample: float = 0.7,
        colsample_bytree: float = 0.7,
        reg_alpha: float = 0.5,
        reg_lambda: float = 2.0,
        **kwargs
    ) -> "XGBoostModel":
        """Build XGBoost model with optimized hyperparameters."""
        self.model = xgb.XGBRegressor(
            n_estimators=2000,
            max_depth=10,
            learning_rate=0.01,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=self.random_state,
            n_jobs=-1,
            verbosity=0
        )
        return self


class SVRModel(BaseModel):
    """Support Vector Regressor for HEA property prediction."""
    
    def __init__(self, random_state: int = 42):
        super().__init__("SVR", random_state)
    
    def build(
        self,
        C: float = 1000.0,
        epsilon: float = 0.01,
        kernel: str = "rbf",
        gamma: str = "scale",
        **kwargs
    ) -> "SVRModel":
        """Build SVR model with optimized hyperparameters."""
        self.model = SVR(
            C=C,
            epsilon=epsilon,
            kernel=kernel,
            gamma=gamma
        )
        return self


class NeuralNetworkModel(BaseModel):
    """Neural Network (MLP) Regressor for HEA property prediction."""
    
    def __init__(self, random_state: int = 42):
        super().__init__("NeuralNetwork", random_state)
    
    def build(
        self,
        hidden_layers: Tuple[int, ...] = (512, 256, 128, 64),
        activation: str = "relu",
        learning_rate_init: float = 0.001,
        max_iter: int = 1500,
        early_stopping: bool = True,
        alpha: float = 0.005,
        **kwargs
    ) -> "NeuralNetworkModel":
        """Build Neural Network model with optimized architecture."""
        self.model = MLPRegressor(
            hidden_layer_sizes=(512, 256, 128, 64),
            activation=activation,
            solver="adam",
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            early_stopping=early_stopping,
            validation_fraction=0.1,
            alpha=alpha,
            random_state=self.random_state,
            verbose=False
        )
        return self


class GradientBoostingModel(BaseModel):
    """Gradient Boosting Regressor for HEA property prediction."""
    
    def __init__(self, random_state: int = 42):
        super().__init__("GradientBoosting", random_state)
    
    def build(
        self,
        n_estimators: int = 1000,
        max_depth: int = 8,
        learning_rate: float = 0.02,
        min_samples_split: int = 5,
        min_samples_leaf: int = 4,
        subsample: float = 0.7,
        **kwargs
    ) -> "GradientBoostingModel":
        """Build Gradient Boosting model."""
        self.model = GradientBoostingRegressor(
            loss="huber",
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            subsample=subsample,
            random_state=self.random_state
        )
        return self


class ModelFactory:
    """Factory class for creating ML models."""
    
    _models = {
        "random_forest": RandomForestModel,
        "xgboost": XGBoostModel,
        "gradient_boosting": GradientBoostingModel,
        "svr": SVRModel,
        "neural_network": NeuralNetworkModel,
    }
    
    @classmethod
    def create(cls, model_type: str, random_state: int = 42) -> BaseModel:
        """
        Create a model instance.
        
        Args:
            model_type: Type of model to create
            random_state: Random seed
        
        Returns:
            Model instance
        """
        if model_type not in cls._models:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(cls._models.keys())}")
        return cls._models[model_type](random_state)
    
    @classmethod
    def available_models(cls) -> list:
        """Get list of available model types."""
        return list(cls._models.keys())
    
    @classmethod
    def create_all(cls, random_state: int = 42) -> Dict[str, BaseModel]:
        """Create instances of all available models."""
        models = {}
        for name in cls._models:
            try:
                models[name] = cls.create(name, random_state)
            except ImportError:
                print(f"Skipping {name}: not installed")
        return models
