
import pandas as pd
import numpy as np
from pathlib import Path

def analyze():
    print("Loading data...")
    try:
        df = pd.read_csv("data/hea_data.csv")
    except FileNotFoundError:
        print("Error: data/hea_data.csv not found.")
        return

    target = "tensile_strength"
    if target not in df.columns:
        print(f"Error: {target} column not found.")
        return

    print(f"\nAnalysis of '{target}':")
    print("-" * 30)
    print(df[target].describe(percentiles=[0.01, 0.05, 0.95, 0.99]))
    print(f"\nSkewness: {df[target].skew():.4f}")
    
    # Check for potential outliers using IQR
    Q1 = df[target].quantile(0.25)
    Q3 = df[target].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[target] < lower_bound) | (df[target] > upper_bound)]
    print(f"\nIQR Outlier Detection:")
    print(f"Lower Bound: {lower_bound:.2f}")
    print(f"Upper Bound: {upper_bound:.2f}")
    print(f"Outliers detected: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
    
    if len(outliers) > 0:
        print("\nTop 5 Highest Values:")
        print(outliers.sort_values(target, ascending=False)[[target]].head())
        print("\nTop 5 Lowest Values:")
        print(outliers.sort_values(target, ascending=True)[[target]].head())

if __name__ == "__main__":
    analyze()
