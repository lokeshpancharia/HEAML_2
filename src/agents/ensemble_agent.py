"""
Ensemble Agent for HEA Property Prediction.

Manages the ensemble of ML models:
- Coordinates predictions from multiple models
- Provides uncertainty quantification
- Selects optimal models based on input characteristics
- Explains model contributions
"""

import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field


@dataclass
class EnsemblePrediction:
    """Structure for ensemble prediction results."""
    mean: float
    uncertainty: float
    confidence_interval: Tuple[float, float]
    model_predictions: Dict[str, float]
    model_weights: Dict[str, float]
    best_model: str
    agreement_score: float  # How much models agree (0-1)


class EnsembleAgent:
    """
    Agent that manages ensemble predictions.
    
    Provides intelligent model selection and combination,
    uncertainty quantification, and explanations.
    """
    
    def __init__(self, ensemble_predictor=None):
        """
        Initialize ensemble agent.
        
        Args:
            ensemble_predictor: EnsemblePredictor instance
        """
        self.ensemble = ensemble_predictor
        self.prediction_history: List[EnsemblePrediction] = []
    
    def set_ensemble(self, ensemble_predictor):
        """Set the ensemble predictor."""
        self.ensemble = ensemble_predictor
    
    def predict(self, features: np.ndarray) -> EnsemblePrediction:
        """
        Make ensemble prediction with full analysis.
        
        Args:
            features: Feature array (scaled)
        
        Returns:
            EnsemblePrediction with detailed results
        """
        if self.ensemble is None:
            raise RuntimeError("Ensemble predictor not set")
        
        # Get prediction with uncertainty
        mean_pred, uncertainty = self.ensemble.predict_with_uncertainty(features)
        
        # Get individual model predictions
        model_preds = self.ensemble.get_model_contributions(features)
        model_preds = {k: float(v[0]) for k, v in model_preds.items()}
        
        # Calculate agreement score
        pred_values = list(model_preds.values())
        if len(pred_values) > 1:
            pred_std = np.std(pred_values)
            pred_range = max(pred_values) - min(pred_values)
            # Agreement is high when std is low relative to mean
            agreement = 1 - min(pred_std / (abs(mean_pred[0]) * 0.2), 1)
        else:
            agreement = 1.0
        
        # Find best model (closest to ensemble mean)
        distances = {
            k: abs(v - mean_pred[0])
            for k, v in model_preds.items()
        }
        best_model = min(distances, key=distances.get)
        
        # Create result
        result = EnsemblePrediction(
            mean=float(mean_pred[0]),
            uncertainty=float(uncertainty[0]),
            confidence_interval=(
                float(mean_pred[0] - 2 * uncertainty[0]),
                float(mean_pred[0] + 2 * uncertainty[0])
            ),
            model_predictions=model_preds,
            model_weights=self.ensemble.model_weights.copy(),
            best_model=best_model,
            agreement_score=agreement
        )
        
        self.prediction_history.append(result)
        return result
    
    def get_model_ranking(self, prediction: EnsemblePrediction) -> List[Tuple[str, float, str]]:
        """
        Rank models for a prediction.
        
        Returns:
            List of (model_name, prediction, status) tuples
        """
        rankings = []
        for name, pred in prediction.model_predictions.items():
            weight = prediction.model_weights.get(name, 0)
            
            if name == prediction.best_model:
                status = "✓ Best match"
            elif abs(pred - prediction.mean) < prediction.uncertainty:
                status = "Within uncertainty"
            else:
                status = "Outlier"
            
            rankings.append((name, pred, status))
        
        # Sort by weight
        rankings.sort(key=lambda x: prediction.model_weights.get(x[0], 0), reverse=True)
        return rankings
    
    def explain_prediction(self, prediction: EnsemblePrediction) -> Dict[str, Any]:
        """
        Generate explanation for a prediction.
        
        Returns:
            Dictionary with explanation components
        """
        # Determine confidence level
        relative_uncertainty = prediction.uncertainty / prediction.mean
        if relative_uncertainty < 0.05:
            confidence = "Very High"
        elif relative_uncertainty < 0.10:
            confidence = "High"
        elif relative_uncertainty < 0.20:
            confidence = "Moderate"
        else:
            confidence = "Low"
        
        # Agreement interpretation
        if prediction.agreement_score > 0.9:
            agreement_text = "Models strongly agree"
        elif prediction.agreement_score > 0.7:
            agreement_text = "Models mostly agree"
        elif prediction.agreement_score > 0.5:
            agreement_text = "Some model disagreement"
        else:
            agreement_text = "Significant model disagreement"
        
        return {
            "predicted_value": f"{prediction.mean:.1f} MPa",
            "confidence_level": confidence,
            "uncertainty": f"±{prediction.uncertainty:.1f} MPa",
            "confidence_interval": f"{prediction.confidence_interval[0]:.1f} - {prediction.confidence_interval[1]:.1f} MPa",
            "model_agreement": agreement_text,
            "best_model": prediction.best_model,
            "model_rankings": self.get_model_ranking(prediction),
            "interpretation": self._generate_interpretation(prediction)
        }
    
    def _generate_interpretation(self, prediction: EnsemblePrediction) -> str:
        """Generate natural language interpretation."""
        ts = prediction.mean
        
        # Tensile strength categories for HEAs
        if ts < 400:
            strength_cat = "relatively low"
            comparison = "typical of softer FCC-dominated alloys"
        elif ts < 600:
            strength_cat = "moderate"
            comparison = "comparable to many commercial alloys"
        elif ts < 800:
            strength_cat = "good"
            comparison = "suitable for structural applications"
        elif ts < 1000:
            strength_cat = "high"
            comparison = "among the stronger HEAs"
        else:
            strength_cat = "excellent"
            comparison = "exceptional for high-entropy alloys"
        
        return (
            f"The predicted tensile strength of {ts:.1f} MPa is {strength_cat}, "
            f"{comparison}. The prediction has {prediction.agreement_score*100:.0f}% "
            f"model agreement, with the {prediction.best_model} model as the primary contributor."
        )
    
    def compare_alloys(
        self,
        predictions: List[EnsemblePrediction],
        names: List[str]
    ) -> Dict[str, Any]:
        """
        Compare predictions for multiple alloys.
        
        Returns:
            Comparison dictionary
        """
        results = []
        for name, pred in zip(names, predictions):
            results.append({
                "name": name,
                "tensile_strength": pred.mean,
                "uncertainty": pred.uncertainty,
                "agreement": pred.agreement_score
            })
        
        # Sort by strength
        results.sort(key=lambda x: x["tensile_strength"], reverse=True)
        
        return {
            "rankings": results,
            "best": results[0]["name"] if results else None,
            "strength_range": (
                min(r["tensile_strength"] for r in results),
                max(r["tensile_strength"] for r in results)
            ) if results else None
        }
    
    def get_feature_importance_summary(self) -> Dict[str, Any]:
        """Get aggregated feature importance from ensemble."""
        if not self.ensemble:
            return {}
        
        importances = self.ensemble.get_feature_importances()
        
        if not importances:
            return {"available": False}
        
        # Average across models that provide importance
        all_importances = np.array(list(importances.values()))
        avg_importance = np.mean(all_importances, axis=0)
        
        return {
            "available": True,
            "averaged": avg_importance.tolist(),
            "by_model": {k: v.tolist() for k, v in importances.items()}
        }
