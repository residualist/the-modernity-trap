"""
14_verify_vif.py

VIF Verification Script
Fact-checks VIF values to verify claims about multicollinearity.

Compares:
- Claimed VIF values (~18 for urbanization, ~15 for log_gdp)
- Reviewer's claimed VIF values (~3)
- Actual calculated VIF values
"""

import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"


def load_data():
    """Load the final regression panel."""
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    
    return df


def prepare_model3_sample(df):
    """
    Filter to Model 3 sample: drop rows with missing values in
    fem_edu, log_gdp, urbanization, v2x_libdem.
    """
    print("\n" + "=" * 80)
    print("Preparing Model 3 Sample")
    print("=" * 80)
    
    # Model 3 variables
    model3_vars = ['fem_edu', 'log_gdp', 'urbanization', 'v2x_libdem', 'tfr']
    
    df_model3 = df[model3_vars].dropna()
    
    print(f"\nOriginal dataset: {len(df):,} rows")
    print(f"Model 3 sample (complete cases): {len(df_model3):,} rows")
    print(f"Rows dropped: {len(df) - len(df_model3):,}")
    
    return df_model3


def calculate_vif_model3(df_model3):
    """
    Calculate VIF for Model 3 variables:
    log_gdp, urbanization, fem_edu, v2x_libdem
    """
    print("\n" + "=" * 80)
    print("Calculating VIF for Model 3 Variables")
    print("=" * 80)
    
    # Variables for VIF calculation
    vif_vars = ['log_gdp', 'urbanization', 'fem_edu', 'v2x_libdem']
    
    # Prepare data matrix (add constant for VIF calculation)
    X = df_model3[vif_vars].values
    X_with_const = add_constant(X)
    
    # Calculate VIF for each variable
    vif_results = {}
    for i, var in enumerate(vif_vars):
        vif_value = variance_inflation_factor(X_with_const, i + 1)  # +1 because const is at index 0
        vif_results[var] = vif_value
    
    return vif_results


def calculate_vif_full_model(df):
    """
    Calculate VIF for full Ghost Variable model including:
    v2x_libdem, fem_edu, israel_x_edu, log_gdp, urbanization, female_labor_force
    """
    print("\n" + "=" * 80)
    print("Calculating VIF for Full Model (Ghost Variable)")
    print("=" * 80)
    
    # Create Israel dummy and interaction
    df['is_israel'] = (df['iso3'] == 'ISR').astype(int)
    df['israel_x_edu'] = df['is_israel'] * df['fem_edu']
    
    # Variables for full model
    full_model_vars = [
        'v2x_libdem', 'fem_edu', 'israel_x_edu',
        'log_gdp', 'urbanization', 'female_labor_force'
    ]
    
    # Filter to complete cases
    df_full = df[full_model_vars].dropna()
    print(f"\nComplete cases for full model: {len(df_full):,} rows")
    
    # Prepare data matrix
    X = df_full[full_model_vars].values
    X_with_const = add_constant(X)
    
    # Calculate VIF for each variable
    vif_results = {}
    for i, var in enumerate(full_model_vars):
        vif_value = variance_inflation_factor(X_with_const, i + 1)
        vif_results[var] = vif_value
    
    return vif_results


def print_vif_comparison(vif_model3, vif_full=None):
    """Print VIF comparison table."""
    print("\n" + "=" * 80)
    print("VIF COMPARISON TABLE")
    print("=" * 80)
    
    # Paper claims (from previous verification)
    paper_claims = {
        'urbanization': 18.9,
        'log_gdp': 15.26,
        'fem_edu': 5.68,
        'v2x_libdem': 5.26
    }
    
    # Reviewer claims (~3 for all)
    reviewer_claims = {
        'urbanization': 3.0,
        'log_gdp': 3.0,
        'fem_edu': 3.0,
        'v2x_libdem': 3.0
    }
    
    print("\n" + "-" * 80)
    print("Model 3 Variables VIF")
    print("-" * 80)
    print(f"{'Variable':<20} {'Paper Claim':<15} {'Reviewer Claim':<15} {'Actual VIF':<15} {'Match':<10}")
    print("-" * 80)
    
    for var in ['log_gdp', 'urbanization', 'fem_edu', 'v2x_libdem']:
        paper_val = paper_claims.get(var, 'N/A')
        reviewer_val = reviewer_claims.get(var, 'N/A')
        actual_val = vif_model3.get(var, None)
        
        if actual_val is not None:
            # Check which claim is closer
            if isinstance(paper_val, (int, float)) and isinstance(reviewer_val, (int, float)):
                paper_diff = abs(actual_val - paper_val)
                reviewer_diff = abs(actual_val - reviewer_val)
                
                if paper_diff < reviewer_diff:
                    match = "Paper OK"
                elif reviewer_diff < paper_diff:
                    match = "Reviewer OK"
                else:
                    match = "Neither"
            else:
                match = "N/A"
            
            print(f"{var:<20} {str(paper_val):<15} {str(reviewer_val):<15} {actual_val:<15.2f} {match:<10}")
        else:
            print(f"{var:<20} {str(paper_val):<15} {str(reviewer_val):<15} {'N/A':<15} {'N/A':<10}")
    
    # Interpretation
    print("\n" + "-" * 80)
    print("Interpretation:")
    print("-" * 80)
    print("VIF < 5:    Low multicollinearity")
    print("VIF 5-10:  Moderate multicollinearity")
    print("VIF > 10:   High multicollinearity (concerning)")
    
    # Check if any VIF > 10
    high_vif_vars = [var for var, vif in vif_model3.items() if vif > 10]
    if high_vif_vars:
        print(f"\nWARNING: Variables with VIF > 10 (high multicollinearity):")
        for var in high_vif_vars:
            print(f"  - {var}: {vif_model3[var]:.2f}")
    
    # Full model VIF if available
    if vif_full:
        print("\n" + "-" * 80)
        print("Full Model (Ghost Variable) VIF")
        print("-" * 80)
        print(f"{'Variable':<25} {'VIF':<15}")
        print("-" * 80)
        for var, vif_val in sorted(vif_full.items(), key=lambda x: x[1], reverse=True):
            print(f"{var:<25} {vif_val:<15.2f}")


def save_results(vif_model3, vif_full=None):
    """Save VIF results to text file."""
    output_file = RESULTS_DIR / "vif_verification_results.txt"
    
    with open(output_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("VIF VERIFICATION RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("This script fact-checks VIF values to verify claims about multicollinearity.\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("MODEL 3 VARIABLES VIF\n")
        f.write("=" * 80 + "\n\n")
        
        # Paper claims
        paper_claims = {
            'urbanization': 18.9,
            'log_gdp': 15.26,
            'fem_edu': 5.68,
            'v2x_libdem': 5.26
        }
        
        f.write("Paper Claims:\n")
        for var, val in sorted(paper_claims.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {var:20s}: {val:.2f}\n")
        
        f.write("\nReviewer Claims (~3 for all):\n")
        f.write("  All variables: ~3.0\n")
        
        f.write("\nActual Calculated VIF:\n")
        for var, vif_val in sorted(vif_model3.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {var:20s}: {vif_val:.2f}\n")
        
        f.write("\n" + "-" * 80 + "\n")
        f.write("Comparison:\n")
        f.write("-" * 80 + "\n")
        for var in ['log_gdp', 'urbanization', 'fem_edu', 'v2x_libdem']:
            paper_val = paper_claims.get(var, 'N/A')
            actual_val = vif_model3.get(var, None)
            if actual_val is not None:
                paper_diff = abs(actual_val - paper_val) if isinstance(paper_val, (int, float)) else None
                reviewer_diff = abs(actual_val - 3.0)
                
                f.write(f"\n{var}:\n")
                f.write(f"  Paper claim: {paper_val}\n")
                f.write(f"  Reviewer claim: ~3.0\n")
                f.write(f"  Actual: {actual_val:.2f}\n")
                if paper_diff is not None:
                    f.write(f"  Difference from paper: {paper_diff:.2f}\n")
                f.write(f"  Difference from reviewer: {reviewer_diff:.2f}\n")
        
        if vif_full:
            f.write("\n\n" + "=" * 80 + "\n")
            f.write("FULL MODEL (GHOST VARIABLE) VIF\n")
            f.write("=" * 80 + "\n\n")
            for var, vif_val in sorted(vif_full.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {var:25s}: {vif_val:.2f}\n")
        
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("INTERPRETATION\n")
        f.write("=" * 80 + "\n\n")
        f.write("VIF < 5:    Low multicollinearity\n")
        f.write("VIF 5-10:  Moderate multicollinearity\n")
        f.write("VIF > 10:   High multicollinearity (concerning)\n")
        
        high_vif_vars = [var for var, vif in vif_model3.items() if vif > 10]
        if high_vif_vars:
            f.write(f"\nVariables with VIF > 10:\n")
            for var in high_vif_vars:
                f.write(f"  - {var}: {vif_model3[var]:.2f}\n")
    
    print(f"\n[OK] Results saved to {output_file}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("VIF VERIFICATION")
    print("=" * 80)
    
    # Load data
    df = load_data()
    
    # Prepare Model 3 sample
    df_model3 = prepare_model3_sample(df)
    
    # Calculate VIF for Model 3
    vif_model3 = calculate_vif_model3(df_model3)
    
    # Calculate VIF for full model
    vif_full = calculate_vif_full_model(df)
    
    # Print comparison
    print_vif_comparison(vif_model3, vif_full)
    
    # Save results
    save_results(vif_model3, vif_full)
    
    print("\n" + "=" * 80)
    print("[OK] Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
