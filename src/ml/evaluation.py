"""
Model Evaluation Module for HEA Property Prediction.

Provides:
- Regression metrics (R², RMSE, MAE)
- Cross-validation evaluation
- Feature importance analysis
- Visualization helpers
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt


class ModelEvaluator:
    """
    Evaluator for ML models with comprehensive metrics and visualizations.
    """
    
    def __init__(self, feature_names: Optional[List[str]] = None):
        """
        Initialize evaluator.
        
        Args:
            feature_names: List of feature names for importance analysis
        """
        self.feature_names = feature_names or []
        self.results: Dict[str, Any] = {}
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
        
        Returns:
            Dictionary of metric names to values
        """
        return {
            "r2": r2_score(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mae": mean_absolute_error(y_true, y_pred),
            "mape": np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
        }
    
    def evaluate_model(
        self,
        model,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Args:
            model: Trained model with predict method
            X_train, y_train: Training data
            X_test, y_test: Test data
            model_name: Name for results storage
        
        Returns:
            Dictionary with all evaluation results
        """
        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Metrics
        train_metrics = self.calculate_metrics(y_train, y_train_pred)
        test_metrics = self.calculate_metrics(y_test, y_test_pred)
        
        results = {
            "model_name": model_name,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "predictions": {
                "train": y_train_pred,
                "test": y_test_pred,
            },
            "actuals": {
                "train": y_train,
                "test": y_test,
            }
        }
        
        self.results[model_name] = results
        return results
    
    def cross_validate(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Perform cross-validation evaluation.
        
        Args:
            model: Model to evaluate
            X: Features
            y: Target
            cv: Number of folds
        
        Returns:
            Dictionary with CV scores
        """
        scores = cross_val_score(model.model, X, y, cv=cv, scoring='r2')
        
        return {
            "cv_r2_mean": scores.mean(),
            "cv_r2_std": scores.std(),
            "cv_scores": scores.tolist(),
        }
    
    def compare_models(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> pd.DataFrame:
        """
        Compare multiple models.
        
        Args:
            models: Dictionary of model_name -> model
            X_test: Test features
            y_test: Test target
        
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for name, model in models.items():
            y_pred = model.predict(X_test)
            metrics = self.calculate_metrics(y_test, y_pred)
            metrics["model"] = name
            results.append(metrics)
        
        return pd.DataFrame(results).set_index("model")
    
    def get_feature_importance_ranking(
        self,
        importances: np.ndarray,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Get ranked feature importances.
        
        Args:
            importances: Feature importance array
            top_n: Number of top features to return
        
        Returns:
            List of (feature_name, importance) tuples
        """
        if len(self.feature_names) != len(importances):
            feature_names = [f"feature_{i}" for i in range(len(importances))]
        else:
            feature_names = self.feature_names
        
        indices = np.argsort(importances)[::-1][:top_n]
        
        return [
            (feature_names[i], importances[i])
            for i in indices
        ]
    
    def plot_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Predicted vs Actual",
        save_path: Optional[Path] = None
    ):
        """Plot predicted vs actual values."""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.scatter(y_true, y_pred, alpha=0.5, edgecolors='none')
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        # Metrics
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        ax.set_xlabel('Actual Tensile Strength (MPa)', fontsize=12)
        ax.set_ylabel('Predicted Tensile Strength (MPa)', fontsize=12)
        ax.set_title(f'{title}\nR² = {r2:.4f}, RMSE = {rmse:.2f} MPa', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        
        return fig
    
    def plot_feature_importance(
        self,
        importances: np.ndarray,
        top_n: int = 15,
        title: str = "Feature Importance",
        save_path: Optional[Path] = None
    ):
        """Plot feature importance bar chart."""
        ranking = self.get_feature_importance_ranking(importances, top_n)
        
        features = [r[0] for r in ranking]
        values = [r[1] for r in ranking]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        y_pos = np.arange(len(features))
        ax.barh(y_pos, values, align='center', color='steelblue')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel('Importance')
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        
        return fig
    
    def plot_residuals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Residual Analysis",
        save_path: Optional[Path] = None
    ):
        """Plot residual analysis."""
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Values (MPa)')
        axes[0].set_ylabel('Residuals (MPa)')
        axes[0].set_title('Residuals vs Predicted')
        axes[0].grid(True, alpha=0.3)
        
        # Residual histogram
        axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--')
        axes[1].set_xlabel('Residual (MPa)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Residual Distribution')
        
        plt.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        
        return fig
    
    def generate_report(self, save_path: Optional[Path] = None) -> str:
        """Generate evaluation report as markdown."""
        report = "# Model Evaluation Report\n\n"
        
        for model_name, result in self.results.items():
            report += f"## {model_name}\n\n"
            
            report += "### Training Metrics\n"
            for metric, value in result["train_metrics"].items():
                report += f"- {metric.upper()}: {value:.4f}\n"
            
            report += "\n### Test Metrics\n"
            for metric, value in result["test_metrics"].items():
                report += f"- {metric.upper()}: {value:.4f}\n"
            
            report += "\n---\n\n"
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
        
        return report
