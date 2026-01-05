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
    
    # Save scaler
    preprocessor.save_scaler(MODELS_DIR / "scaler.joblib")
    
    # Step 3: Train ensemble with all 5 models
    print("\n[3/4] Training ensemble model...")
    ensemble = EnsemblePredictor(
        model_types=["random_forest", "xgboost", "gradient_boosting", "svr", "neural_network"],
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
