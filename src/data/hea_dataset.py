"""
Synthetic HEA Dataset Generator for Cu-based alloys.

Generates realistic tensile strength data based on:
- Literature-based correlations between composition/features and properties
- Physical constraints and domain knowledge
- Random variations to simulate experimental uncertainty
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import itertools
import random

from .feature_engineering import FeatureEngineer


class HEADatasetGenerator:
    """
    Generates synthetic dataset for Cu-based HEA tensile strength prediction.
    
    The tensile strength model is based on empirical correlations from literature:
    - VEC affects phase stability and strength
    - Atomic size mismatch (δ) contributes to solid solution strengthening
    - Mixing enthalpy influences phase formation
    - Composition-weighted properties contribute to base strength
    """
    
    def __init__(self, seed: int = 42):
        """Initialize generator with random seed for reproducibility."""
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        self.feature_engineer = FeatureEngineer()
        
        # Base elements for Cu-based HEAs
        self.primary_elements = ["Cu", "Fe", "Ni", "Cr", "Co"]
        self.secondary_elements = ["Al", "Ti", "Mn", "V", "Zr"]
        
        # Processing methods with strength modifiers (based on literature)
        # Higher values = stronger material
        self.processing_methods = {
            "as_cast": {"strength_modifier": 1.0, "noise_factor": 0.10},
            "annealed": {"strength_modifier": 0.90, "noise_factor": 0.06},  # Softer, more ductile
            "hot_rolled": {"strength_modifier": 1.15, "noise_factor": 0.07},  # Work hardening
            "cold_rolled": {"strength_modifier": 1.30, "noise_factor": 0.08},  # More work hardening
            "sps": {"strength_modifier": 1.20, "noise_factor": 0.05},  # Spark Plasma Sintering - fine grain
            "slm": {"strength_modifier": 1.25, "noise_factor": 0.09},  # Selective Laser Melting - rapid solidification
        }
        
        # Tensile strength model parameters (empirically derived)
        self.ts_base = 400  # Base tensile strength (MPa)
        self.ts_coefficients = {
            "VEC": 25,  # Higher VEC -> stronger in FCC alloys
            "delta": 30,  # Solid solution strengthening
            "delta_H_mix": -2,  # Negative enthalpy -> stability
            "omega": 5,  # Phase stability indicator
            "n_elements": 20,  # Complexity contribution
            "T_m_avg": 0.15,  # Melting point correlation
        }
        
        # Element-specific contributions to strength (MPa per at%)
        self.element_strength_contrib = {
            "Cu": 2.0, "Fe": 4.5, "Ni": 4.0, "Cr": 5.0, "Co": 4.5,
            "Al": 3.5, "Ti": 6.0, "Mn": 3.0, "V": 5.5, "Zr": 4.0,
        }
    
    def generate_random_composition(
        self,
        n_elements: int = 5,
        min_cu: float = 0.05,
        max_cu: float = 0.50
    ) -> Dict[str, float]:
        """
        Generate a random Cu-based HEA composition.
        
        Args:
            n_elements: Number of elements in the alloy (4-6 typical for HEAs)
            min_cu: Minimum Cu atomic fraction
            max_cu: Maximum Cu atomic fraction
        
        Returns:
            Dictionary of element symbols to atomic fractions.
        """
        # Always include Cu
        composition = {"Cu": np.random.uniform(min_cu, max_cu)}
        remaining = 1.0 - composition["Cu"]
        
        # Select additional elements
        other_primary = [e for e in self.primary_elements if e != "Cu"]
        n_primary = min(n_elements - 1, len(other_primary))
        
        if n_elements > len(self.primary_elements):
            n_secondary = n_elements - len(self.primary_elements)
            selected_secondary = random.sample(self.secondary_elements, n_secondary)
        else:
            n_secondary = 0
            selected_secondary = []
        
        selected_primary = random.sample(other_primary, n_primary)
        all_elements = selected_primary + selected_secondary
        
        # Generate random fractions for other elements
        fractions = np.random.dirichlet(np.ones(len(all_elements)))
        fractions = fractions * remaining
        
        for elem, frac in zip(all_elements, fractions):
            composition[elem] = frac
        
        return composition
    
    def generate_systematic_compositions(
        self,
        n_samples: int = 100,
        element_sets: Optional[List[List[str]]] = None
    ) -> List[Dict[str, float]]:
        """
        Generate systematic compositions covering the design space.
        
        Args:
            n_samples: Number of compositions to generate
            element_sets: List of element combinations to sample from
        
        Returns:
            List of composition dictionaries.
        """
        if element_sets is None:
            # Default: quinary and quaternary systems with expanded quaternary coverage
            element_sets = [
                # Quinary systems (5 elements)
                ["Cu", "Fe", "Ni", "Cr", "Co"],  # Cantor-like with Cu
                ["Cu", "Fe", "Ni", "Cr", "Al"],
                ["Cu", "Fe", "Co", "Al", "Ti"],
                ["Cu", "Ni", "Cr", "Co", "Mn"],
                ["Cu", "Fe", "Ni", "Al", "Ti"],
                
                # Quaternary systems (4 elements) - Extended coverage
                ["Cu", "Fe", "Ni", "Cr"],
                ["Cu", "Fe", "Ni", "Co"],
                ["Cu", "Fe", "Ni", "Al"],
                ["Cu", "Fe", "Cr", "Co"],
                ["Cu", "Ni", "Cr", "Co"],
                ["Cu", "Cr", "Co", "Ti"],
                ["Cu", "Fe", "Ni", "V"],
                ["Cu", "Ni", "Al", "Ti"],
                ["Cu", "Fe", "Co", "Mn"],
                ["Cu", "Ni", "Cr", "Al"],
                ["Cu", "Fe", "Al", "Ti"],
                ["Cu", "Co", "Al", "Mn"],
            ]
        
        compositions = []
        samples_per_set = n_samples // len(element_sets)
        
        for elements in element_sets:
            n_elem = len(elements)
            
            for _ in range(samples_per_set):
                # Generate compositions with varying Cu content (5-50%)
                cu_fraction = np.random.uniform(0.05, 0.50)
                remaining = 1.0 - cu_fraction
                
                other_elements = [e for e in elements if e != "Cu"]
                fractions = np.random.dirichlet(np.ones(len(other_elements)))
                fractions = fractions * remaining
                
                comp = {"Cu": cu_fraction}
                for elem, frac in zip(other_elements, fractions):
                    comp[elem] = frac
                
                compositions.append(comp)
        
        return compositions
    
    def calculate_tensile_strength(
        self,
        features: Dict[str, float],
        composition: Dict[str, float],
        processing_method: str = "as_cast"
    ) -> float:
        """
        Calculate synthetic tensile strength based on features and processing.
        
        This uses a physics-informed model with empirical coefficients.
        
        Args:
            features: Calculated feature dictionary
            composition: Element composition dictionary
            processing_method: Manufacturing method (as_cast, annealed, hot_rolled, cold_rolled, sps, slm)
        
        Returns:
            Predicted tensile strength in MPa
        """
        ts = self.ts_base
        
        # Feature-based contributions
        ts += self.ts_coefficients["VEC"] * features["VEC"]
        ts += self.ts_coefficients["delta"] * features["delta"]
        ts += self.ts_coefficients["delta_H_mix"] * features["delta_H_mix"]
        ts += self.ts_coefficients["omega"] * min(features["omega"], 10)
        ts += self.ts_coefficients["n_elements"] * features["n_elements"]
        ts += self.ts_coefficients["T_m_avg"] * (features["T_m_avg"] - 1500)
        
        # Element-specific contributions
        for element, fraction in composition.items():
            if element in self.element_strength_contrib:
                ts += self.element_strength_contrib[element] * fraction * 100
        
        # VEC-based phase effects
        vec = features["VEC"]
        if vec < 6.87:  # BCC phase region
            ts += 50  # BCC generally stronger
        elif vec > 8.0:  # FCC phase region
            ts -= 20  # FCC generally more ductile
        
        # Solid solution strengthening from atomic mismatch
        delta = features["delta"]
        if delta < 6.6:  # Single phase region
            ts += 15 * delta  # Strengthening effect
        else:  # Multi-phase/intermetallic region
            ts += 30  # Possible precipitation strengthening
        
        # Apply processing method modifier
        proc_info = self.processing_methods.get(processing_method, self.processing_methods["as_cast"])
        ts = ts * proc_info["strength_modifier"]
        
        # Add realistic noise based on processing method variability
        noise_factor = proc_info["noise_factor"]
        noise = np.random.normal(0, ts * noise_factor)
        ts += noise
        
        # Ensure physical bounds
        ts = max(200, min(ts, 1800))  # Extended range for processed materials
        
        return ts
    
    def generate_dataset(
        self,
        n_samples: int = 500,
        save_path: Optional[Path] = None,
        include_processing: bool = True
    ) -> pd.DataFrame:
        """
        Generate complete dataset with features, processing method, and tensile strength.
        
        Args:
            n_samples: Number of base compositions to generate
            save_path: Optional path to save CSV file
            include_processing: Whether to generate samples for each processing method
        
        Returns:
            DataFrame with features and target variable
        """
        # Generate compositions
        compositions = self.generate_systematic_compositions(n_samples)
        
        # Add some random compositions for diversity
        n_random = n_samples // 5
        for _ in range(n_random):
            n_elem = np.random.choice([4, 5, 6])
            compositions.append(self.generate_random_composition(n_elem))
        
        # Calculate features and target
        data = []
        processing_methods_list = list(self.processing_methods.keys()) if include_processing else ["as_cast"]
        
        for comp in compositions:
            features = self.feature_engineer.calculate_all_features(comp)
            
            # Generate sample for each processing method
            for proc_method in processing_methods_list:
                ts = self.calculate_tensile_strength(features, comp, proc_method)
                
                # Encode processing method as numeric features
                proc_features = {
                    f"proc_{pm}": 1.0 if pm == proc_method else 0.0 
                    for pm in self.processing_methods.keys()
                }
                
                row = {**features, **proc_features, "processing_method": proc_method, "tensile_strength": ts}
                data.append(row)
        
        df = pd.DataFrame(data)
        
        # Save if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(save_path, index=False)
            print(f"Dataset saved to {save_path}")
            print(f"Shape: {df.shape}")
            print(f"Processing methods: {processing_methods_list}")
            print(f"Tensile Strength range: {df['tensile_strength'].min():.1f} - {df['tensile_strength'].max():.1f} MPa")
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names (excluding target)."""
        sample_comp = {"Cu": 0.2, "Fe": 0.2, "Ni": 0.2, "Cr": 0.2, "Co": 0.2}
        features = self.feature_engineer.calculate_all_features(sample_comp)
        return list(features.keys())


if __name__ == "__main__":
    # Generate and save dataset
    from src.config import DATA_DIR
    
    generator = HEADatasetGenerator(seed=42)
    df = generator.generate_dataset(
        n_samples=600,
        save_path=DATA_DIR / "hea_data.csv"
    )
    
    print("\nDataset Statistics:")
    print(df.describe())
