"""
Training Script for HEA Property Prediction Models.

Generates dataset, trains ensemble, and evaluates performance.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import DATA_DIR, MODELS_DIR, ml_config
from src.data.hea_dataset import HEADatasetGenerator
from src.data.preprocessing import DataPreprocessor
from src.ml.ensemble import EnsemblePredictor
from src.ml.evaluation import ModelEvaluator


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("HEA Multi-Agent Property Prediction - Training Pipeline")
    print("=" * 60)
    
    # Step 1: Generate dataset
    print("\n[1/4] Generating synthetic dataset...")
    data_path = DATA_DIR / "hea_data.csv"
    
    if not data_path.exists():
        generator = HEADatasetGenerator(seed=ml_config.random_state)
        df = generator.generate_dataset(n_samples=600, save_path=data_path)
    else:
        print(f"Using existing dataset: {data_path}")
    
    # Step 2: Preprocess data
    print("\n[2/4] Preprocessing data...")
    preprocessor = DataPreprocessor(random_state=ml_config.random_state)
    data = preprocessor.preprocess_pipeline(data_path, test_size=ml_config.test_size)
    
    print(f"  Training samples: {data['n_train']}")
    print(f"  Test samples: {data['n_test']}")
    print(f"  Features: {data['n_features']}")
    
    # Save scaler
    preprocessor.save_scaler(MODELS_DIR / "scaler.joblib")
    
    # Step 3: Train ensemble
    print("\n[3/4] Training ensemble model...")
    ensemble = EnsemblePredictor(
        model_types=["random_forest", "xgboost", "svr", "neural_network"],
        strategy="stacking",
        random_state=ml_config.random_state
    )
    
    ensemble.train(
        data["X_train"],
        data["y_train"],
        cv_folds=ml_config.cv_folds
    )
    
    # Save ensemble
    ensemble.save(MODELS_DIR / "ensemble")
    
    # Step 4: Evaluate
    print("\n[4/4] Evaluating model...")
    evaluator = ModelEvaluator(feature_names=data["feature_names"])
    
    results = evaluator.evaluate_model(
        ensemble,
        data["X_train"], data["y_train"],
        data["X_test"], data["y_test"],
        model_name="Ensemble"
    )
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print("\nTest Set Performance:")
    for metric, value in results["test_metrics"].items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    # Generate plots
    print("\nGenerating evaluation plots...")
    evaluator.plot_predictions(
        data["y_test"],
        results["predictions"]["test"],
        title="Ensemble: Predicted vs Actual",
        save_path=MODELS_DIR / "predictions.png"
    )
    
    # Feature importance (from Random Forest)
    importances = ensemble.get_feature_importances()
    if "random_forest" in importances:
        evaluator.plot_feature_importance(
            importances["random_forest"],
            top_n=15,
            title="Feature Importance (Random Forest)",
            save_path=MODELS_DIR / "feature_importance.png"
        )
    
    # Save report
    report = evaluator.generate_report(save_path=MODELS_DIR / "evaluation_report.md")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Models saved to: {MODELS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
