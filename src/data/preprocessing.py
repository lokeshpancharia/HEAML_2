"""
Data Preprocessing Module for HEA ML Pipeline.

Handles:
- Data loading and validation
- Feature scaling/normalization
- Train/test splitting
- Cross-validation setup
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib


class DataPreprocessor:
    """
    Preprocessor for HEA dataset.
    
    Handles scaling, splitting, and validation of data for ML models.
    """
    
    def __init__(
        self,
        scaler_type: str = "standard",
        random_state: int = 42
    ):
        """
        Initialize preprocessor.
        
        Args:
            scaler_type: Type of scaler ("standard" or "minmax")
            random_state: Random seed for reproducibility
        """
        self.scaler_type = scaler_type
        self.random_state = random_state
        
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        self.feature_names: List[str] = []
        self.target_name: str = "tensile_strength"
        self.is_fitted: bool = False
    
    def load_data(self, data_path: Path) -> pd.DataFrame:
        """Load dataset from CSV file."""
        return pd.read_csv(data_path)
    
    def prepare_features_target(
        self,
        df: pd.DataFrame,
        target_col: str = "tensile_strength",
        exclude_cols: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separate features and target from dataframe.
        
        Args:
            df: Input dataframe
            target_col: Name of target column
            exclude_cols: Columns to exclude from features
        
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        exclude_cols = exclude_cols or []
        exclude_cols.append(target_col)
        
        # Also exclude string columns like 'processing_method' (we use one-hot encoded versions)
        if "processing_method" in df.columns:
            exclude_cols.append("processing_method")
        
        # Exclude other target variables from real dataset
        for extra_col in ["yield_strength", "elongation", "yield_strength_MPa", "elongation_pct"]:
            if extra_col in df.columns:
                exclude_cols.append(extra_col)
        
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        self.feature_names = feature_cols
        self.target_name = target_col
        
        X = df[feature_cols]
        y = df[target_col]
        
        return X, y
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit scaler and transform features."""
        X_scaled = self.scaler.fit_transform(X)
        self.is_fitted = True
        return X_scaled
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform")
        return self.scaler.transform(X)
    
    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform scaled features."""
        return self.scaler.inverse_transform(X_scaled)
    
    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        stratify: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Fraction for test set
            stratify: Whether to stratify (for classification)
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=None  # Not applicable for regression
        )
    
    def get_cv_splits(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = 5
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate cross-validation splits.
        
        Args:
            X: Feature matrix
            y: Target vector
            n_splits: Number of CV folds
        
        Returns:
            List of (train_indices, val_indices) tuples
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        return list(kf.split(X, y))
    
    def preprocess_pipeline(
        self,
        data_path: Path,
        test_size: float = 0.2
    ) -> Dict[str, Any]:
        """
        Complete preprocessing pipeline.
        
        Args:
            data_path: Path to dataset CSV
            test_size: Fraction for test set
        
        Returns:
            Dictionary with processed data and metadata
        """
        # Load data
        df = self.load_data(data_path)
        
        # Separate features and target
        X, y = self.prepare_features_target(df)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(
            X.values, y.values, test_size
        )
        
        # Scale features
        X_train_scaled = self.fit_transform(pd.DataFrame(X_train, columns=self.feature_names))
        X_test_scaled = self.transform(pd.DataFrame(X_test, columns=self.feature_names))
        
        return {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "scaler": self.scaler,
            "n_features": len(self.feature_names),
            "n_train": len(X_train),
            "n_test": len(X_test),
        }
    
    def save_scaler(self, path: Path):
        """Save fitted scaler to file."""
        joblib.dump(self.scaler, path)
    
    def load_scaler(self, path: Path):
        """Load scaler from file."""
        self.scaler = joblib.load(path)
        self.is_fitted = True
    
    def validate_composition(self, composition: Dict[str, float]) -> Tuple[bool, str]:
        """
        Validate an HEA composition.
        
        Supports both quaternary (4 elements) and quinary (5+ elements) HEAs.
        Cu content can range from 1% to 50%.
        
        Args:
            composition: Dictionary of element -> atomic fraction
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check sum to 1
        total = sum(composition.values())
        if not (0.99 <= total <= 1.01):
            return False, f"Composition fractions must sum to 1.0, got {total:.3f}"
        
        # Check for negative values
        if any(v < 0 for v in composition.values()):
            return False, "Composition fractions cannot be negative"
        
        # Check for Cu presence (Cu-based HEA requirement)
        cu_content = composition.get("Cu", 0)
        if cu_content < 0.01:
            return False, "Cu-based HEAs require Cu content >= 1%"
        if cu_content > 0.55:
            return False, f"Cu content ({cu_content*100:.1f}%) exceeds maximum 55%"
        
        # Check minimum elements for HEA definition (quaternary = 4 elements)
        # Principal elements are those with >3% content
        n_elements = len([v for v in composition.values() if v > 0.03])
        if n_elements < 4:
            return False, f"HEAs require at least 4 principal elements (>3%), got {n_elements}"
        
        return True, "Valid composition"


if __name__ == "__main__":
    from src.config import DATA_DIR
    
    # Test preprocessing
    preprocessor = DataPreprocessor()
    data = preprocessor.preprocess_pipeline(DATA_DIR / "hea_data.csv")
    
    print("Preprocessing complete:")
    print(f"Training samples: {data['n_train']}")
    print(f"Test samples: {data['n_test']}")
    print(f"Features: {data['n_features']}")
