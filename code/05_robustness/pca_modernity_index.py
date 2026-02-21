"""
13_pca_modernity_index.py

PCA Modernity Index Robustness Check
Addresses Peer Review #4: VIF/Multicollinearity issue by combining
highly correlated "Modernity Package" variables into a single index.

The Modernity Package variables:
- log_gdp (Log GDP per capita)
- urbanization (Urbanization rate)
- fem_edu (Female tertiary education)

These are combined via PCA into a single "Modernity Index" to reduce multicollinearity.
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"
OUTPUT_FILE = RESULTS_DIR / "pca_robustness_results.txt"


def load_and_prepare_data():
    """Load data and create Israel dummy (matching script 09)."""
    print("=" * 80)
    print("Loading and Preparing Data")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    
    # Create binary dummy variable for Israel (matching script 09)
    df['is_israel'] = (df['iso3'] == 'ISR').astype(int)
    
    print(f"Israel observations: {df['is_israel'].sum()}")
    
    return df


def prepare_modernity_variables(df):
    """
    Select and prepare Modernity Package variables for PCA.
    Returns standardized data and original dataframe subset.
    """
    print("\n" + "=" * 80)
    print("Preparing Modernity Package Variables")
    print("=" * 80)
    
    # Select Modernity Package variables
    modernity_vars = ['log_gdp', 'urbanization', 'fem_edu']
    
    # Keep all columns for later regression, but drop rows with missing modernity vars
    df_modernity = df.dropna(subset=modernity_vars)
    print(f"\nComplete cases: {len(df_modernity):,} rows")
    print(f"Countries: {df_modernity['iso3'].nunique()}")
    
    # Extract just the modernity variables for PCA
    X = df_modernity[modernity_vars].values
    
    # Print descriptive statistics
    print("\nDescriptive Statistics (Before Standardization):")
    print(df_modernity[modernity_vars].describe())
    
    # Standardize the data (Mean=0, Variance=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("\n[OK] Data standardized (Mean=0, Variance=1)")
    print(f"  Scaled data shape: {X_scaled.shape}")
    print(f"  Mean (should be ~0): {X_scaled.mean(axis=0)}")
    print(f"  Std (should be ~1): {X_scaled.std(axis=0)}")
    
    return X_scaled, df_modernity, modernity_vars, scaler


def run_pca(X_scaled, modernity_vars):
    """
    Perform Principal Component Analysis to extract PC1.
    Returns PC1 scores and PCA object.
    """
    print("\n" + "=" * 80)
    print("Running Principal Component Analysis")
    print("=" * 80)
    
    # Run PCA
    pca = PCA(n_components=1)
    pc1_scores = pca.fit_transform(X_scaled)
    
    # Get explained variance ratio
    explained_variance_ratio = pca.explained_variance_ratio_[0]
    
    print(f"\nPC1 Explained Variance Ratio: {explained_variance_ratio:.4f} ({explained_variance_ratio*100:.2f}%)")
    
    if explained_variance_ratio >= 0.70:
        print("[OK] VALID: PC1 explains >=70% of variance. Combining variables is justified.")
    else:
        print("⚠ WARNING: PC1 explains <70% of variance. Consider alternative approaches.")
    
    # Get feature loadings (components)
    loadings = pca.components_[0]
    
    print("\nPC1 Feature Loadings:")
    for var, loading in zip(modernity_vars, loadings):
        print(f"  {var:15s}: {loading:8.4f}")
    
    # Check if loadings are roughly equal (all positive or all negative)
    loadings_abs = np.abs(loadings)
    loadings_std = np.std(loadings_abs)
    loadings_mean = np.mean(loadings_abs)
    cv = loadings_std / loadings_mean  # Coefficient of variation
    
    print(f"\nLoadings Statistics:")
    print(f"  Mean absolute loading: {loadings_mean:.4f}")
    print(f"  Std of absolute loadings: {loadings_std:.4f}")
    print(f"  Coefficient of variation: {cv:.4f}")
    
    if cv < 0.3:
        print("[OK] VALID: Loadings are roughly equal. Variables move together.")
    else:
        print("⚠ WARNING: Loadings vary substantially. Variables may not move together.")
    
    return pc1_scores.flatten(), pca, loadings


def correct_sign(pc1_scores, df_modernity):
    """
    Correct sign of PC1 so that "High Index" = "High Modernity".
    Checks correlation with log_gdp and flips if negative.
    """
    print("\n" + "=" * 80)
    print("Sign Correction")
    print("=" * 80)
    
    # Calculate correlation between PC1 and log_gdp
    correlation = np.corrcoef(pc1_scores, df_modernity['log_gdp'].values)[0, 1]
    
    print(f"\nCorrelation between PC1 and log_gdp: {correlation:.4f}")
    
    if correlation < 0:
        print("[OK] Sign correction needed: PC1 is negatively correlated with log_gdp")
        print("  Multiplying PC1 by -1 so that High Index = High Modernity")
        pc1_scores_corrected = -pc1_scores
        correlation_corrected = np.corrcoef(pc1_scores_corrected, df_modernity['log_gdp'].values)[0, 1]
        print(f"  After correction, correlation: {correlation_corrected:.4f}")
    else:
        print("[OK] No sign correction needed: PC1 is positively correlated with log_gdp")
        pc1_scores_corrected = pc1_scores
    
    return pc1_scores_corrected


def run_regression_with_modernity_index(df_modernity, modernity_index):
    """
    Run Ghost Variable model using Modernity Index instead of separate variables.
    """
    print("\n" + "=" * 80)
    print("Running Regression with Modernity Index")
    print("=" * 80)
    
    # Add modernity index to dataframe
    df_model = df_modernity.copy()
    df_model['modernity_index'] = modernity_index
    
    # Create Israel interaction term
    df_model['israel_x_modernity'] = df_model['is_israel'] * df_model['modernity_index']
    
    # Prepare model variables (include iso3 for reporting, but not in regression)
    model_vars = [
        'tfr', 'v2x_libdem', 'modernity_index', 'israel_x_modernity',
        'female_labor_force', 'year', 'iso3'
    ]
    
    df_regression = df_model[model_vars].dropna()
    print(f"\nComplete cases for regression: {len(df_regression):,} rows")
    print(f"Countries: {df_regression['iso3'].nunique()}")
    
    # Run regression
    formula = 'tfr ~ v2x_libdem + modernity_index + israel_x_modernity + female_labor_force + C(year)'
    
    print(f"\nModel formula: {formula}")
    print("Using robust standard errors (HC1)")
    
    model = smf.ols(formula, data=df_regression).fit(cov_type='HC1')
    
    return model, df_regression


def print_results(pca, loadings, explained_variance, model, modernity_vars):
    """Print PCA and regression results."""
    print("\n" + "=" * 80)
    print("PCA SUMMARY")
    print("=" * 80)
    print(f"\nExplained Variance Ratio (PC1): {explained_variance:.4f} ({explained_variance*100:.2f}%)")
    print("\nFeature Loadings:")
    for var, loading in zip(modernity_vars, loadings):
        print(f"  {var:15s}: {loading:8.4f}")
    
    print("\n" + "=" * 80)
    print("REGRESSION SUMMARY")
    print("=" * 80)
    print(model.summary())
    
    # Extract key coefficients
    print("\n" + "=" * 80)
    print("KEY RESULTS")
    print("=" * 80)
    
    dem_coef = model.params.get('v2x_libdem', None)
    dem_pval = model.pvalues.get('v2x_libdem', None)
    modernity_coef = model.params.get('modernity_index', None)
    modernity_pval = model.pvalues.get('modernity_index', None)
    israel_mod_coef = model.params.get('israel_x_modernity', None)
    israel_mod_pval = model.pvalues.get('israel_x_modernity', None)
    
    print(f"\nDemocracy (v2x_libdem):")
    print(f"  Coefficient: {dem_coef:.6f}")
    print(f"  P-value: {dem_pval:.6f}")
    print(f"  Significant: {'Yes' if dem_pval < 0.05 else 'No'}")
    
    print(f"\nModernity Index:")
    print(f"  Coefficient: {modernity_coef:.6f}")
    print(f"  P-value: {modernity_pval:.6f}")
    print(f"  Significant: {'Yes' if modernity_pval < 0.05 else 'No'}")
    if modernity_pval < 0.001:
        print("  [OK] GOAL ACHIEVED: Modernity Index is highly significant (p < 0.001)")
    
    print(f"\nIsrael × Modernity Index:")
    print(f"  Coefficient: {israel_mod_coef:.6f}")
    print(f"  P-value: {israel_mod_pval:.6f}")
    print(f"  Significant: {'Yes' if israel_mod_pval < 0.05 else 'No'}")
    
    print(f"\nModel R²: {model.rsquared:.3f}")
    print(f"Observations: {len(model.model.exog):,}")
    
    # Check goal
    print("\n" + "=" * 80)
    print("GOAL CHECK")
    print("=" * 80)
    if modernity_pval < 0.001:
        print("[OK] Modernity Index is highly significant (p < 0.001)")
    else:
        print("[X] Modernity Index is not highly significant (p >= 0.001)")
    
    if dem_pval >= 0.05:
        print("[OK] Democracy remains insignificant/weak (p >= 0.05)")
    else:
        print("[WARN] Democracy becomes significant (p < 0.05)")


def save_results(pca, loadings, explained_variance, model, modernity_vars):
    """Save results to text file."""
    print("\n" + "=" * 80)
    print("Saving Results")
    print("=" * 80)
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PCA MODERNITY INDEX ROBUSTNESS CHECK\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("This analysis addresses Peer Review #4: VIF/Multicollinearity issue\n")
        f.write("by combining highly correlated 'Modernity Package' variables into a single index.\n\n")
        
        f.write("Modernity Package Variables:\n")
        for var in modernity_vars:
            f.write(f"  - {var}\n")
        f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("PCA SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Explained Variance Ratio (PC1): {explained_variance:.4f} ({explained_variance*100:.2f}%)\n\n")
        
        if explained_variance >= 0.70:
            f.write("[OK] VALID: PC1 explains >=70% of variance. Combining variables is justified.\n\n")
        else:
            f.write("⚠ WARNING: PC1 explains <70% of variance.\n\n")
        
        f.write("PC1 Feature Loadings:\n")
        for var, loading in zip(modernity_vars, loadings):
            f.write(f"  {var:15s}: {loading:8.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("REGRESSION SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("Model: tfr ~ v2x_libdem + modernity_index + israel_x_modernity + female_labor_force + C(year)\n")
        f.write("Standard Errors: Robust (HC1)\n\n")
        
        f.write(str(model.summary()))
        
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("KEY RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        dem_coef = model.params.get('v2x_libdem', None)
        dem_pval = model.pvalues.get('v2x_libdem', None)
        modernity_coef = model.params.get('modernity_index', None)
        modernity_pval = model.pvalues.get('modernity_index', None)
        israel_mod_coef = model.params.get('israel_x_modernity', None)
        israel_mod_pval = model.pvalues.get('israel_x_modernity', None)
        
        f.write(f"Democracy (v2x_libdem):\n")
        f.write(f"  Coefficient: {dem_coef:.6f}\n")
        f.write(f"  P-value: {dem_pval:.6f}\n")
        f.write(f"  Significant: {'Yes' if dem_pval < 0.05 else 'No'}\n\n")
        
        f.write(f"Modernity Index:\n")
        f.write(f"  Coefficient: {modernity_coef:.6f}\n")
        f.write(f"  P-value: {modernity_pval:.6f}\n")
        f.write(f"  Significant: {'Yes' if modernity_pval < 0.05 else 'No'}\n")
        if modernity_pval < 0.001:
            f.write("  [OK] GOAL ACHIEVED: Modernity Index is highly significant (p < 0.001)\n\n")
        else:
            f.write("  [X] Modernity Index is not highly significant (p >= 0.001)\n\n")
        
        f.write(f"Israel × Modernity Index:\n")
        f.write(f"  Coefficient: {israel_mod_coef:.6f}\n")
        f.write(f"  P-value: {israel_mod_pval:.6f}\n")
        f.write(f"  Significant: {'Yes' if israel_mod_pval < 0.05 else 'No'}\n\n")
        
        f.write(f"Model R²: {model.rsquared:.3f}\n")
        f.write(f"Observations: {len(model.model.exog):,}\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("INTERPRETATION\n")
        f.write("=" * 80 + "\n\n")
        
        if modernity_pval < 0.001:
            f.write("[OK] The Modernity Index successfully captures the combined effect of\n")
            f.write("  GDP, urbanization, and education, reducing multicollinearity.\n\n")
        else:
            f.write("⚠ The Modernity Index may not fully capture the combined effect.\n\n")
        
        if dem_pval >= 0.05:
            f.write("[OK] Democracy remains statistically insignificant, supporting the\n")
            f.write("  Ghost Variable hypothesis even after addressing multicollinearity.\n\n")
        else:
            f.write("[WARN] Democracy becomes significant after using the Modernity Index.\n")
            f.write("  This may indicate additional mechanisms beyond the Modernity Package.\n\n")
    
    print(f"[OK] Results saved to {OUTPUT_FILE}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("PCA MODERNITY INDEX ROBUSTNESS CHECK")
    print("=" * 80)
    
    # Load data
    df = load_and_prepare_data()
    
    # Prepare modernity variables
    X_scaled, df_modernity, modernity_vars, scaler = prepare_modernity_variables(df)
    
    # Run PCA
    pc1_scores, pca, loadings = run_pca(X_scaled, modernity_vars)
    
    # Correct sign
    modernity_index = correct_sign(pc1_scores, df_modernity)
    
    # Run regression
    model, df_regression = run_regression_with_modernity_index(df_modernity, modernity_index)
    
    # Print results
    explained_variance = pca.explained_variance_ratio_[0]
    print_results(pca, loadings, explained_variance, model, modernity_vars)
    
    # Save results
    save_results(pca, loadings, explained_variance, model, modernity_vars)
    
    print("\n" + "=" * 80)
    print("[OK] Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
