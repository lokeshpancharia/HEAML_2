
import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to path
# When running as python src/verify_model.py from project root
sys.path.insert(0, os.getcwd())

from src.ml.ensemble import EnsemblePredictor
from src.data.feature_engineering import FeatureEngineer
from src.data.preprocessing import DataPreprocessor
from src.config import DATA_DIR, MODELS_DIR

def verify_prediction():
    print("1. Loading training data info...")
    df_train = pd.read_csv(DATA_DIR / "hea_data.csv")
    
    # Get feature names from training data
    exclude = ['tensile_strength', 'yield_strength', 'processing_method', 
               'elongation', 'yield_strength_MPa', 'elongation_pct']
    feature_names = [c for c in df_train.columns if c not in exclude]
    print(f"   Expected features ({len(feature_names)}): {feature_names[:5]}...")
    
    print("\n2. Initializing components...")
    fe = FeatureEngineer()
    e = EnsemblePredictor()
    preprocessor = DataPreprocessor()
    
    print("3. Loading model and scaler...")
    e.load(MODELS_DIR / "ensemble")
    preprocessor.load_scaler(MODELS_DIR / "scaler.joblib")
    # Manually set feature names for preprocessor as they aren't saved in scaler
    preprocessor.feature_names = feature_names
    
    print("\n4. Generating features for test composition...")
    comp_str = "Cu20Fe20Ni20Cr20Co20"
    comp = fe.composition_from_formula(comp_str)
    
    feats = fe.calculate_all_features(comp, processing_method="as_cast")
    
    print(f"   Generated {len(feats)} features.")
    
    # Create DataFrame
    df_pred = pd.DataFrame([feats])
    
    # Add missing columns with 0
    for col in feature_names:
        if col not in df_pred.columns:
            df_pred[col] = 0.0
            
    # Reorder to match training
    df_pred = df_pred.reindex(columns=feature_names)
    
    # Scale features!
    print("   Scaling features...")
    X_scaled = preprocessor.transform(df_pred)
    
    print(f"   Prediction input shape: {X_scaled.shape}")
    
    print("\n5. Running prediction...")
    try:
        pred, unc = e.predict_with_uncertainty(X_scaled)
        print(f"   SUCCESS!")
        print(f"   Composition: {comp_str}")
        print(f"   Prediction: {pred[0]:.2f} MPa")
        print(f"   Uncertainty: ±{unc[0]:.2f} MPa")
        return True
    except Exception as ex:
        print(f"   FAILED: {ex}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    verify_prediction()
