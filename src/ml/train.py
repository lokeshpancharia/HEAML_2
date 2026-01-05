"""
Training Script for HEA Property Prediction Models.

Supports:
1. REAL experimental data from MPEA database (1700+ samples from literature)
2. Additional literature data
3. Synthetic data fallback
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import DATA_DIR, MODELS_DIR, ml_config
from src.data.preprocessing import DataPreprocessor
from src.ml.ensemble import EnsemblePredictor
from src.ml.evaluation import ModelEvaluator
import pandas as pd
import joblib


def main(use_mpea_data: bool = True):
    """
    Main training pipeline.
    
    Args:
        use_mpea_data: If True, use real MPEA database. Otherwise, use synthetic.
    """
    print("=" * 60)
    print("HEA Multi-Agent Property Prediction - Training Pipeline")
    print("=" * 60)
    
    data_path = DATA_DIR / "hea_data.csv"
    
    # Step 1: Load/Generate dataset
    if use_mpea_data:
        print("\n[1/4] Loading REAL MPEA experimental database...")
        
        try:
            from src.data.mpea_loader import MPEADatabaseLoader
            
            # Load MPEA database
            loader = MPEADatabaseLoader()
            stats = loader.get_statistics()
            print(f"  MPEA database: {stats['total_entries']} total, {stats['with_tensile_strength']} with UTS")
            
            # Process MPEA data
            mpea_df = loader.prepare_for_training(
                augment=True,
                augment_factor=2  # 2x augmentation for MPEA
            )
            
            # Try to add literature data if available
            try:
                from src.data.real_hea_dataset import RealHEADataset
                lit_dataset = RealHEADataset()
                lit_df = lit_dataset.generate_dataset_with_features(augment=True, augment_factor=4)
                
                # Combine datasets
                # Get common columns
                common_cols = list(set(mpea_df.columns) & set(lit_df.columns))
                mpea_subset = mpea_df[common_cols]
                lit_subset = lit_df[common_cols]
                
                combined_df = pd.concat([mpea_subset, lit_subset], ignore_index=True)
                print(f"  Combined: {len(mpea_subset)} MPEA + {len(lit_subset)} literature = {len(combined_df)} samples")
                
            except Exception as e:
                print(f"  Note: Using only MPEA data (literature data unavailable: {e})")
                combined_df = mpea_df
            
            # Save combined data
            combined_df.to_csv(data_path, index=False)
            print(f"  Saved to: {data_path}")
            print(f"  Tensile Strength range: {combined_df['tensile_strength'].min():.1f} - {combined_df['tensile_strength'].max():.1f} MPa")
            
        except Exception as e:
            print(f"  MPEA loading failed: {e}")
            print("  Falling back to literature data...")
            from src.data.real_hea_dataset import RealHEADataset
            dataset = RealHEADataset()
            combined_df = dataset.generate_dataset_with_features(save_path=data_path, augment=True, augment_factor=8)
    else:
        print("\n[1/4] Generating synthetic dataset...")
        from src.data.hea_dataset import HEADatasetGenerator
        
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
    
    # Step 2a: Feature Selection
    print("\n[2/4a] Performing Feature Selection...")
    # Use valid names if possible
    X_train_df = pd.DataFrame(data["X_train"], columns=data["feature_names"])
    X_test_df = pd.DataFrame(data["X_test"], columns=data["feature_names"])
    
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import SelectFromModel
    
    # Step 2a: Feature Selection (Disabled for R2 maximization - we need every bit of signal)
    # print("\n[2/4a] Performing Feature Selection...")
    # ... (code removed/commented)
    print("\n[2/4a] Feature Selection SKIPPED (Using all features)")
    # IMPORTANT: Ensure feature_names matches data["X_train"] columns
    # In preprocessing, we already set preprocessor.feature_names
    
    # Save feature names for inference (Critical for scaler order)
    joblib.dump(data["feature_names"], MODELS_DIR / "feature_names.joblib")
    
    # Save scaler
    preprocessor.save_scaler(MODELS_DIR / "scaler.joblib")
    
    # Step 3: Train ensemble with all 5 models
    print("\n[3/4] Training ensemble model (with Log-Transform Target)...")
    ensemble = EnsemblePredictor(
        model_types=["random_forest", "xgboost", "gradient_boosting", "svr", "neural_network"],
        strategy="stacking",
        random_state=ml_config.random_state
    )
    
    import numpy as np
    # Log-transform target for training to stabilize variance
    y_train_log = np.log1p(data["y_train"])
    
    ensemble.train(
        data["X_train"],
        y_train_log,
        cv_folds=ml_config.cv_folds
    )
    
    # Save ensemble
    ensemble.save(MODELS_DIR / "ensemble")
    
    # Save log-transform flag
    joblib.dump(True, MODELS_DIR / "log_target.joblib")
    
    # Step 4: Evaluate
    print("\n[4/4] Evaluating model...")
    evaluator = ModelEvaluator(feature_names=data["feature_names"])
    
    # For evaluation, we need predictions on ORIGINAL scale
    # 1. Predict on test set (returns log values)
    y_pred_log = ensemble.predict(data["X_test"])
    # 2. Inverse transform
    y_pred = np.expm1(y_pred_log)
    
    # Also get training predictions for report
    y_train_pred_log = ensemble.predict(data["X_train"])
    y_train_pred = np.expm1(y_train_pred_log)
    
    # Manually calculate metrics since we have custom transform
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    
    print("\n" + "=" * 60)
    print("RESULTS (Original Scale MPa)")
    print("=" * 60)
    
    test_r2 = r2_score(data["y_test"], y_pred)
    test_mae = mean_absolute_error(data["y_test"], y_pred)
    test_rmse = np.sqrt(mean_squared_error(data["y_test"], y_pred))
    
    print(f"Test R²: {test_r2:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")

    # Pass original values to evaluator for report generation
    # We create a dummy ensemble wrapper or just bypass evaluate_model for the text report
    # The ModelEvaluator.evaluate_model runs predictions internally, so we should update it or just use its plotting functions
    
    results = {
        "test_metrics": {"r2": test_r2, "mae": test_mae, "rmse": test_rmse},
        "predictions": {"test": y_pred}
    }
    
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
