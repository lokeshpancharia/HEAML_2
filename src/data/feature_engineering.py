"""
Feature Engineering for High Entropy Alloys.

This module calculates thermodynamic and physical parameters that influence
the mechanical properties of HEAs, particularly tensile strength.

Key features:
- Valence Electron Concentration (VEC)
- Atomic size mismatch parameter (δ)
- Mixing enthalpy (ΔH_mix)
- Mixing entropy (ΔS_mix)
- Omega parameter (Ω)
- Electronegativity difference (Δχ)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class ElementProperties:
    """Physical and chemical properties of elements."""
    symbol: str
    atomic_number: int
    atomic_radius: float  # pm
    electronegativity: float  # Pauling scale
    valence_electrons: int
    melting_point: float  # K
    density: float  # g/cm³


# Element property database for common HEA elements
# Extended to cover all 32 elements in MPEA database
ELEMENT_DATABASE: Dict[str, ElementProperties] = {
    # Transition metals (common HEA elements)
    "Cu": ElementProperties("Cu", 29, 128, 1.90, 11, 1358, 8.96),
    "Fe": ElementProperties("Fe", 26, 126, 1.83, 8, 1811, 7.87),
    "Ni": ElementProperties("Ni", 28, 124, 1.91, 10, 1728, 8.90),
    "Cr": ElementProperties("Cr", 24, 128, 1.66, 6, 2180, 7.19),
    "Co": ElementProperties("Co", 27, 125, 1.88, 9, 1768, 8.90),
    "Mn": ElementProperties("Mn", 25, 127, 1.55, 7, 1519, 7.21),
    "V": ElementProperties("V", 23, 134, 1.63, 5, 2183, 6.11),
    "Ti": ElementProperties("Ti", 22, 147, 1.54, 4, 1941, 4.51),
    "Sc": ElementProperties("Sc", 21, 162, 1.36, 3, 1814, 2.99),
    
    # Refractory metals
    "Zr": ElementProperties("Zr", 40, 160, 1.33, 4, 2128, 6.52),
    "Nb": ElementProperties("Nb", 41, 146, 1.60, 5, 2750, 8.57),
    "Mo": ElementProperties("Mo", 42, 139, 2.16, 6, 2896, 10.28),
    "Hf": ElementProperties("Hf", 72, 159, 1.30, 4, 2506, 13.31),
    "Ta": ElementProperties("Ta", 73, 146, 1.50, 5, 3290, 16.69),
    "W": ElementProperties("W", 74, 139, 2.36, 6, 3695, 19.25),
    "Re": ElementProperties("Re", 75, 137, 1.90, 7, 3459, 21.02),
    
    # Main group metals
    "Al": ElementProperties("Al", 13, 143, 1.61, 3, 933, 2.70),
    "Mg": ElementProperties("Mg", 12, 160, 1.31, 2, 923, 1.74),
    "Ca": ElementProperties("Ca", 20, 197, 1.00, 2, 1115, 1.55),
    "Li": ElementProperties("Li", 3, 152, 0.98, 1, 454, 0.53),
    "Zn": ElementProperties("Zn", 30, 134, 1.65, 12, 693, 7.14),
    "Ga": ElementProperties("Ga", 31, 135, 1.81, 3, 303, 5.91),
    "Sn": ElementProperties("Sn", 50, 140, 1.96, 4, 505, 7.31),
    "Ag": ElementProperties("Ag", 47, 144, 1.93, 11, 1235, 10.49),
    
    # Noble metals and lanthanides
    "Pd": ElementProperties("Pd", 46, 137, 2.20, 10, 1828, 12.02),
    "Y": ElementProperties("Y", 39, 180, 1.22, 3, 1799, 4.47),
    "Nd": ElementProperties("Nd", 60, 181, 1.14, 3, 1297, 7.01),
    
    # Metalloids and non-metals (interstitials/additives)
    "Si": ElementProperties("Si", 14, 118, 1.90, 4, 1687, 2.33),
    "Ge": ElementProperties("Ge", 32, 122, 2.01, 4, 1211, 5.32),
    "B": ElementProperties("B", 5, 85, 2.04, 3, 2349, 2.34),
    "C": ElementProperties("C", 6, 77, 2.55, 4, 3823, 2.27),
    "N": ElementProperties("N", 7, 75, 3.04, 5, 63, 1.25),  # Use cryogenic mp
}

# Binary mixing enthalpy data (kJ/mol) - Miedema model approximations
# Format: MIXING_ENTHALPY[(A, B)] where A < B alphabetically
MIXING_ENTHALPY: Dict[tuple, float] = {
    ("Al", "Co"): -19, ("Al", "Cr"): -10, ("Al", "Cu"): -1, ("Al", "Fe"): -11,
    ("Al", "Mn"): -19, ("Al", "Ni"): -22, ("Al", "Ti"): -30, ("Al", "V"): -16,
    ("Al", "Zr"): -44, ("Co", "Cr"): -4, ("Co", "Cu"): 6, ("Co", "Fe"): -1,
    ("Co", "Mn"): -5, ("Co", "Ni"): 0, ("Co", "Ti"): -28, ("Co", "V"): -14,
    ("Cr", "Cu"): 12, ("Cr", "Fe"): -1, ("Cr", "Mn"): 2, ("Cr", "Ni"): -7,
    ("Cr", "Ti"): -7, ("Cr", "V"): -2, ("Cu", "Fe"): 13, ("Cu", "Mn"): 4,
    ("Cu", "Ni"): 4, ("Cu", "Ti"): -9, ("Cu", "V"): 5, ("Cu", "Zr"): -23,
    ("Fe", "Mn"): 0, ("Fe", "Ni"): -2, ("Fe", "Ti"): -17, ("Fe", "V"): -7,
    ("Mn", "Ni"): -8, ("Mn", "Ti"): -8, ("Mn", "V"): -1, ("Ni", "Ti"): -35,
    ("Ni", "V"): -18, ("Ti", "V"): -2, ("Ti", "Zr"): 0,
}


class FeatureEngineer:
    """
    Feature engineering for HEA property prediction.
    
    Calculates thermodynamic and physical parameters from alloy compositions.
    """
    
    def __init__(self, elements: Optional[List[str]] = None):
        """
        Initialize feature engineer.
        
        Args:
            elements: List of elements to consider. If None, uses all available.
        """
        self.elements = elements or list(ELEMENT_DATABASE.keys())
        self.gas_constant = 8.314  # J/(mol·K)
    
    def get_element_property(self, element: str) -> ElementProperties:
        """Get properties for an element."""
        if element not in ELEMENT_DATABASE:
            raise ValueError(f"Element {element} not in database")
        return ELEMENT_DATABASE[element]
    
    def calculate_vec(self, composition: Dict[str, float]) -> float:
        """
        Calculate Valence Electron Concentration (VEC).
        
        VEC = Σ(c_i * VEC_i)
        
        VEC is a key indicator for phase stability:
        - VEC < 6.87: BCC phase
        - VEC > 8.0: FCC phase
        - 6.87 < VEC < 8.0: Mixed BCC+FCC
        """
        vec = 0.0
        for element, fraction in composition.items():
            props = self.get_element_property(element)
            vec += fraction * props.valence_electrons
        return vec
    
    def calculate_atomic_size_mismatch(self, composition: Dict[str, float]) -> float:
        """
        Calculate atomic size mismatch parameter (δ).
        
        δ = √(Σ c_i * (1 - r_i/r̄)²) * 100
        
        where r̄ = Σ c_i * r_i (average atomic radius)
        
        δ < 6.6% suggests solid solution formation.
        """
        # Calculate average radius
        avg_radius = sum(
            fraction * self.get_element_property(element).atomic_radius
            for element, fraction in composition.items()
        )
        
        # Calculate mismatch
        delta_squared = sum(
            fraction * (1 - self.get_element_property(element).atomic_radius / avg_radius) ** 2
            for element, fraction in composition.items()
        )
        
        return np.sqrt(delta_squared) * 100
    
    def calculate_mixing_enthalpy(self, composition: Dict[str, float]) -> float:
        """
        Calculate mixing enthalpy (ΔH_mix) using Miedema's model.
        
        ΔH_mix = Σ Σ 4 * ΔH_ij * c_i * c_j (for i ≠ j)
        """
        elements = list(composition.keys())
        n = len(elements)
        delta_h = 0.0
        
        for i in range(n):
            for j in range(i + 1, n):
                elem_i, elem_j = elements[i], elements[j]
                c_i, c_j = composition[elem_i], composition[elem_j]
                
                # Get binary enthalpy (ensure alphabetical order)
                key = tuple(sorted([elem_i, elem_j]))
                h_ij = MIXING_ENTHALPY.get(key, 0)
                
                delta_h += 4 * h_ij * c_i * c_j
        
        return delta_h
    
    def calculate_mixing_entropy(self, composition: Dict[str, float]) -> float:
        """
        Calculate configurational mixing entropy (ΔS_mix).
        
        ΔS_mix = -R * Σ c_i * ln(c_i)
        
        For ideal solutions, in J/(mol·K).
        """
        entropy = 0.0
        for fraction in composition.values():
            if fraction > 0:
                entropy -= fraction * np.log(fraction)
        return self.gas_constant * entropy
    
    def calculate_omega(self, composition: Dict[str, float]) -> float:
        """
        Calculate Omega parameter (Ω).
        
        Ω = T_m * ΔS_mix / |ΔH_mix|
        
        Ω > 1.1 and δ < 6.6% suggests solid solution formation.
        """
        # Calculate average melting temperature
        t_m = sum(
            fraction * self.get_element_property(element).melting_point
            for element, fraction in composition.items()
        )
        
        delta_s = self.calculate_mixing_entropy(composition)
        delta_h = abs(self.calculate_mixing_enthalpy(composition) * 1000)  # Convert to J/mol
        
        if delta_h < 1e-10:  # Avoid division by zero
            return 100.0  # Large value indicating stability
        
        return t_m * delta_s / delta_h
    
    def calculate_electronegativity_diff(self, composition: Dict[str, float]) -> float:
        """
        Calculate electronegativity difference (Δχ).
        
        Δχ = √(Σ c_i * (χ_i - χ̄)²)
        """
        # Calculate average electronegativity
        avg_chi = sum(
            fraction * self.get_element_property(element).electronegativity
            for element, fraction in composition.items()
        )
        
        # Calculate difference
        delta_chi_squared = sum(
            fraction * (self.get_element_property(element).electronegativity - avg_chi) ** 2
            for element, fraction in composition.items()
        )
        
        return np.sqrt(delta_chi_squared)
    
    def calculate_average_melting_point(self, composition: Dict[str, float]) -> float:
        """Calculate composition-weighted average melting point (K)."""
        return sum(
            fraction * self.get_element_property(element).melting_point
            for element, fraction in composition.items()
        )
    
    def calculate_theoretical_density(self, composition: Dict[str, float]) -> float:
        """Calculate theoretical density (g/cm³) using rule of mixtures."""
        return sum(
            fraction * self.get_element_property(element).density
            for element, fraction in composition.items()
        )
    
    # Processing method constants for feature generation
    PROCESSING_METHODS = ["as_cast", "annealed", "hot_rolled", "cold_rolled", "sps", "slm"]
    
    def calculate_all_features(
        self, 
        composition: Dict[str, float],
        processing_method: str = "as_cast"
    ) -> Dict[str, float]:
        """
        Calculate all features for a given composition.
        
        Args:
            composition: Dictionary mapping element symbols to atomic fractions.
                        Fractions should sum to 1.0.
            processing_method: Manufacturing method for one-hot encoding.
                              Options: as_cast, annealed, hot_rolled, cold_rolled, sps, slm
        
        Returns:
            Dictionary of feature names to values.
        """
        # Normalize composition
        total = sum(composition.values())
        composition = {k: v / total for k, v in composition.items()}
        
        features = {
            # Composition features
            **{f"at_{elem}": composition.get(elem, 0.0) for elem in self.elements},
            
            # Thermodynamic features
            "VEC": self.calculate_vec(composition),
            "delta": self.calculate_atomic_size_mismatch(composition),
            "delta_H_mix": self.calculate_mixing_enthalpy(composition),
            "delta_S_mix": self.calculate_mixing_entropy(composition),
            "omega": self.calculate_omega(composition),
            "delta_chi": self.calculate_electronegativity_diff(composition),
            
            # Interaction features (Physics-based)
            "VEC_x_delta": self.calculate_vec(composition) * self.calculate_atomic_size_mismatch(composition),
            "omega_x_dH": self.calculate_omega(composition) * abs(self.calculate_mixing_enthalpy(composition)),
            "VEC_x_Tm": self.calculate_vec(composition) * self.calculate_average_melting_point(composition),
            "density_x_Tm": self.calculate_theoretical_density(composition) * self.calculate_average_melting_point(composition),
            "delta_x_chi": self.calculate_atomic_size_mismatch(composition) * self.calculate_electronegativity_diff(composition),
            
            # Advanced Polynomial & Physics Features (Optimization for R2 > 0.9)
            "VEC_squared": self.calculate_vec(composition) ** 2,
            "delta_squared": self.calculate_atomic_size_mismatch(composition) ** 2,
            "delta_H_over_Tm": self.calculate_mixing_enthalpy(composition) / (self.calculate_average_melting_point(composition) + 1e-6),
            "VEC_x_chi": self.calculate_vec(composition) * self.calculate_electronegativity_diff(composition),
            
            # Physical features
            "T_m_avg": self.calculate_average_melting_point(composition),
            "density": self.calculate_theoretical_density(composition),
            
            # Derived features
            "n_elements": len([v for v in composition.values() if v > 0.01]),
            
            # Processing method one-hot encoding
            **{f"proc_{pm}": 1.0 if pm == processing_method else 0.0 
               for pm in self.PROCESSING_METHODS},
        }
        
        return features
    
    def composition_from_formula(self, formula: str) -> Dict[str, float]:
        """
        Parse a composition formula string to dictionary.
        
        Examples:
            "Cu20Fe20Ni20Cr20Co20" -> {"Cu": 0.2, "Fe": 0.2, "Ni": 0.2, "Cr": 0.2, "Co": 0.2}
            "CuFeNiCrCo" -> {"Cu": 0.2, "Fe": 0.2, "Ni": 0.2, "Cr": 0.2, "Co": 0.2} (equiatomic)
        """
        import re
        
        # Find all element-number pairs
        pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
        matches = re.findall(pattern, formula)
        
        composition = {}
        for element, amount in matches:
            if element:
                # If no number, assume equiatomic (will normalize later)
                value = float(amount) if amount else 1.0
                composition[element] = value
        
        # Normalize to atomic fractions
        total = sum(composition.values())
        composition = {k: v / total for k, v in composition.items()}
        
        return composition
    
    def features_to_dataframe(self, compositions: List[Dict[str, float]]) -> pd.DataFrame:
        """Convert list of compositions to feature DataFrame."""
        features_list = [self.calculate_all_features(comp) for comp in compositions]
        return pd.DataFrame(features_list)
