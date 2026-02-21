"""
18b_j_curve_test.py

J-Curve Test: Formal Test for Fertility Recovery at High Development
Tests whether the relationship between Democracy/Modernity and TFR exhibits
a J-curve (recovery at high levels) by adding quadratic terms to the model.

Replicates the logic of 18_final_table_generation.py exactly.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"

OUTPUT_FILE = RESULTS_DIR / "j_curve_test_results.txt"
OUTPUT_TABLE_S1 = RESULTS_DIR / "table_S1_j_curve.md"


def load_data():
    """Load the final regression panel."""
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")
    
    return df


def filter_data(df):
    """
    Filter to complete cases for all required variables.
    Must match filter_data() in 18_final_table_generation.py exactly (N=2,989).
    """
    print("\n" + "=" * 80)
    print("Filtering Data")
    print("=" * 80)
    
    # Required variables - must match script 18 exactly
    required_vars = [
        'tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 
        'fem_edu', 'female_labor_force'
    ]
    
    print(f"\nRequired variables: {required_vars}")
    print(f"Initial observations: {len(df):,}")
    
    df_filtered = df[required_vars + ['year', 'iso3']].dropna(subset=required_vars)
    
    print(f"Complete cases: {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")
    
    return df_filtered


def create_modernity_index(df):
    """
    Create Modernity Index using PCA on log_gdp, urbanization, fem_edu.
    Exactly matches create_modernity_index() in 18_final_table_generation.py.
    """
    print("\n" + "=" * 80)
    print("Creating Modernity Index (PCA)")
    print("=" * 80)
    
    modernity_vars = ['log_gdp', 'urbanization', 'fem_edu']
    
    # Extract modernity variables
    X = df[modernity_vars].values
    
    print(f"\nModernity variables: {modernity_vars}")
    print(f"Data shape: {X.shape}")
    
    # Standardize the data (Mean=0, Variance=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("\n[OK] Data standardized (Mean=0, Variance=1)")
    
    # Run PCA
    pca = PCA(n_components=1)
    pc1_scores = pca.fit_transform(X_scaled)
    
    # Flatten to 1D array
    pc1_scores = pc1_scores.flatten()
    
    # Get explained variance
    explained_variance = pca.explained_variance_ratio_[0]
    print(f"\nPCA Results:")
    print(f"  Explained variance (PC1): {explained_variance:.4f} ({explained_variance*100:.2f}%)")
    print(f"  PC1 loadings: {pca.components_[0]}")
    
    # Check correlation with log_gdp
    correlation = np.corrcoef(pc1_scores, df['log_gdp'].values)[0, 1]
    print(f"\nInitial correlation with log_gdp: {correlation:.4f}")
    
    # Flip sign if negative correlation (ensure positive correlation with GDP)
    if correlation < 0:
        pc1_scores = -pc1_scores
        correlation = np.corrcoef(pc1_scores, df['log_gdp'].values)[0, 1]
        print("[OK] Flipped sign to ensure positive correlation")
    
    print(f"Final correlation with log_gdp: {correlation:.4f}")
    
    # Add to dataframe
    df['modernity_index'] = pc1_scores
    
    # Print descriptive statistics
    print("\nModernity Index Statistics:")
    print(f"  Mean: {df['modernity_index'].mean():.4f}")
    print(f"  Std: {df['modernity_index'].std():.4f}")
    print(f"  Min: {df['modernity_index'].min():.4f}")
    print(f"  Max: {df['modernity_index'].max():.4f}")
    
    return df, pca, scaler


def create_quadratic_terms(df):
    """
    Create quadratic terms for J-curve testing:
    - dem_sq = v2x_libdem ** 2
    - mod_sq = modernity_index ** 2
    """
    print("\n" + "=" * 80)
    print("Creating Quadratic Terms")
    print("=" * 80)
    
    # Create quadratic terms
    df['dem_sq'] = df['v2x_libdem'] ** 2
    df['mod_sq'] = df['modernity_index'] ** 2
    
    print(f"\nQuadratic Democracy (dem_sq):")
    print(f"  Mean: {df['dem_sq'].mean():.4f}")
    print(f"  Std: {df['dem_sq'].std():.4f}")
    print(f"  Min: {df['dem_sq'].min():.4f}")
    print(f"  Max: {df['dem_sq'].max():.4f}")
    
    print(f"\nQuadratic Modernity (mod_sq):")
    print(f"  Mean: {df['mod_sq'].mean():.4f}")
    print(f"  Std: {df['mod_sq'].std():.4f}")
    print(f"  Min: {df['mod_sq'].min():.4f}")
    print(f"  Max: {df['mod_sq'].max():.4f}")
    
    return df


def run_model_a_democracy_jcurve(df):
    """
    Model A: Democracy J-Curve Test
    tfr ~ v2x_libdem + dem_sq + modernity_index + female_labor_force + C(year)
    Uses country-clustered standard errors (consistent with Table 2A).
    """
    print("\n" + "=" * 80)
    print("Running Model A: Democracy J-Curve Test")
    print("=" * 80)
    print("Formula: tfr ~ v2x_libdem + dem_sq + modernity_index + female_labor_force + C(year)")
    print("Standard errors: clustered by country")
    
    formula = 'tfr ~ v2x_libdem + dem_sq + modernity_index + female_labor_force + C(year)'
    model = smf.ols(formula, data=df).fit(
        cov_type='cluster',
        cov_kwds={'groups': df['iso3']},
    )
    
    print(f"N observations: {len(df):,}")
    print(f"N clusters (countries): {df['iso3'].nunique()}")
    print(f"R-squared: {model.rsquared:.4f}")
    
    return model


def run_model_b_modernity_jcurve(df):
    """
    Model B: Modernity J-Curve Test
    tfr ~ v2x_libdem + modernity_index + mod_sq + female_labor_force + C(year)
    Uses country-clustered standard errors (consistent with Table 2A).
    """
    print("\n" + "=" * 80)
    print("Running Model B: Modernity J-Curve Test")
    print("=" * 80)
    print("Formula: tfr ~ v2x_libdem + modernity_index + mod_sq + female_labor_force + C(year)")
    print("Standard errors: clustered by country")
    
    formula = 'tfr ~ v2x_libdem + modernity_index + mod_sq + female_labor_force + C(year)'
    model = smf.ols(formula, data=df).fit(
        cov_type='cluster',
        cov_kwds={'groups': df['iso3']},
    )
    
    print(f"N observations: {len(df):,}")
    print(f"N clusters (countries): {df['iso3'].nunique()}")
    print(f"R-squared: {model.rsquared:.4f}")
    
    return model


def _format_coef_se(coef, se, pval, decimals=2):
    """Format coefficient with significance stars and SE in parentheses."""
    stars = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
    return f"{coef:.{decimals}f}{stars}<br>({se:.{decimals}f})"


def save_table_s1_md(model_a, model_b, n_obs, n_clusters):
    """Generate Table S1 in markdown format (paper-style)."""
    def cell(coef, se, pval):
        s = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
        se_dec = 3 if abs(se) < 0.1 else 2
        coef_dec = 3 if abs(coef) < 0.1 and abs(coef) >= 0.001 else 2
        return f"{coef:.{coef_dec}f}{s}<br>({se:.{se_dec}f})"

    def get_param(model, name, default=(0, 1, 1)):
        if name in model.params.index:
            return (model.params[name], model.bse[name], model.pvalues[name])
        return default

    # Model A: v2x_libdem, dem_sq, modernity_index, female_labor_force
    a_dem, a_dem_se, a_dem_p = get_param(model_a, "v2x_libdem")
    a_dem_sq, a_dem_sq_se, a_dem_sq_p = get_param(model_a, "dem_sq")
    a_mod, a_mod_se, a_mod_p = get_param(model_a, "modernity_index")
    a_flf, a_flf_se, a_flf_p = get_param(model_a, "female_labor_force")

    # Model B: v2x_libdem, modernity_index, mod_sq, female_labor_force
    b_dem, b_dem_se, b_dem_p = get_param(model_b, "v2x_libdem")
    b_mod, b_mod_se, b_mod_p = get_param(model_b, "modernity_index")
    b_mod_sq, b_mod_sq_se, b_mod_sq_p = get_param(model_b, "mod_sq")
    b_flf, b_flf_se, b_flf_p = get_param(model_b, "female_labor_force")

    lines = [
        "# Table S1: Formal Tests for Non-Linearity (J-Curve Hypothesis)",
        "",
        "| **Variable**                    | **Model A (Democracy J-Curve)**    | **Model B (Modernity J-Curve)**    |",
        "| ------------------------------- | ---------------------------------- | ---------------------------------- |",
        f"| **Liberal Democracy (Linear)**  | {cell(a_dem, a_dem_se, a_dem_p)}   | {cell(b_dem, b_dem_se, b_dem_p)}   |",
        f"| **Liberal Democracy (Squared)** | {cell(a_dem_sq, a_dem_sq_se, a_dem_sq_p)}   | —                                  |",
        f"| **Modernity Index (Linear)**    | {cell(a_mod, a_mod_se, a_mod_p)}   | {cell(b_mod, b_mod_se, b_mod_p)}   |",
        f"| **Modernity Index (Squared)**   | —                                  | {cell(b_mod_sq, b_mod_sq_se, b_mod_sq_p)}   |",
        f"| **Female Labor Force**          | {cell(a_flf, a_flf_se, a_flf_p)}   | {cell(b_flf, b_flf_se, b_flf_p)}   |",
        "| **Controls**                    | Year FE                            | Year FE                            |",
        f"| **R²**                       | {model_a.rsquared:.3f}                              | {model_b.rsquared:.3f}                              |",
        f"| **Observations (N)**            | {n_obs:,}                              | {n_obs:,}                              |",
        "",
        f"_Note: Standard errors in parentheses. * p < 0.05, ** p < 0.01, *** p < 0.001. All models use cluster-robust standard errors (by country, N={n_clusters} clusters)._",
        "",
    ]
    with open(OUTPUT_TABLE_S1, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Table S1 saved to {OUTPUT_TABLE_S1}")


def extract_quadratic_results(model, quadratic_var_name):
    """Extract coefficient and p-value for quadratic term."""
    coefs = model.params
    pvalues = model.pvalues
    
    if quadratic_var_name in coefs.index:
        coef = coefs[quadratic_var_name]
        pval = pvalues[quadratic_var_name]
        is_significant = pval < 0.05
        is_positive = coef > 0
        
        return {
            'coefficient': coef,
            'pvalue': pval,
            'is_significant': is_significant,
            'is_positive': is_positive
        }
    else:
        return None


def print_model_results(model, model_name, quadratic_var_name):
    """Print model results and check for J-curve."""
    print("\n" + "=" * 80)
    print(f"{model_name} - FULL SUMMARY")
    print("=" * 80)
    print(model.summary())
    
    # Extract quadratic term results
    quad_results = extract_quadratic_results(model, quadratic_var_name)
    
    print("\n" + "=" * 80)
    print(f"{model_name} - QUADRATIC TERM ANALYSIS")
    print("=" * 80)
    
    if quad_results is None:
        print(f"\n[X] ERROR: Quadratic term '{quadratic_var_name}' not found in model.")
        return None
    
    print(f"\nQuadratic Term: {quadratic_var_name}")
    print(f"  Coefficient: {quad_results['coefficient']:.6f}")
    print(f"  P-value: {quad_results['pvalue']:.6f}")
    print(f"  Significant: {'Yes' if quad_results['is_significant'] else 'No'} (p {'<' if quad_results['is_significant'] else '>='} 0.05)")
    print(f"  Positive: {'Yes' if quad_results['is_positive'] else 'No'}")
    
    # Verdict
    print(f"\n{model_name} - VERDICT:")
    if not quad_results['is_significant']:
        print("  [OK] SUCCESS: No J-Curve detected.")
        print(f"    The quadratic term is not significant (p = {quad_results['pvalue']:.6f}).")
        print("    The relationship is linear (or non-significant quadratic).")
        verdict = "SUCCESS"
    elif quad_results['is_positive'] and quad_results['is_significant']:
        print("  [!] WARNING: J-Curve detected!")
        print(f"    The quadratic term is positive and significant (coef = {quad_results['coefficient']:.6f}, p = {quad_results['pvalue']:.6f}).")
        print("    This suggests fertility RECOVERS at high levels (J-curve/U-shape).")
        verdict = "WARNING"
    else:
        print("  [OK] SUCCESS: No J-Curve detected.")
        print(f"    The quadratic term is negative and significant (coef = {quad_results['coefficient']:.6f}, p = {quad_results['pvalue']:.6f}).")
        print("    This suggests an accelerating decline (inverted U-shape), not recovery.")
        verdict = "SUCCESS"
    
    return {
        'model': model,
        'quadratic_results': quad_results,
        'verdict': verdict
    }


def save_results(model_a_results, model_b_results, df, pca, scaler):
    """Save results to text file."""
    print("\n" + "=" * 80)
    print("Saving Results")
    print("=" * 80)
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("J-CURVE TEST RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("This analysis formally tests the 'J-Curve' hypothesis by adding\n")
        f.write("quadratic terms to the main model. A positive significant quadratic\n")
        f.write("term would indicate fertility recovery at high development levels.\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("SAMPLE CHARACTERISTICS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Observations: {len(df):,}\n")
        f.write(f"Countries: {df['iso3'].nunique()}\n")
        f.write(f"Year range: {df['year'].min()} - {df['year'].max()}\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("MODERNITY INDEX (PCA) DETAILS\n")
        f.write("=" * 80 + "\n\n")
        f.write("Variables: log_gdp, urbanization, fem_edu\n")
        f.write(f"Explained variance (PC1): {pca.explained_variance_ratio_[0]:.4f} ({pca.explained_variance_ratio_[0]*100:.2f}%)\n")
        f.write(f"PC1 loadings: {pca.components_[0]}\n")
        f.write(f"\nModernity Index Statistics:\n")
        f.write(f"  Mean: {df['modernity_index'].mean():.4f}\n")
        f.write(f"  Std: {df['modernity_index'].std():.4f}\n\n")
        
        # Model A Results
        f.write("=" * 80 + "\n")
        f.write("MODEL A: DEMOCRACY J-CURVE TEST\n")
        f.write("=" * 80 + "\n\n")
        f.write("Formula: tfr ~ v2x_libdem + dem_sq + modernity_index + female_labor_force + C(year)\n")
        f.write("Standard Errors: Cluster-robust (by country, N=161 clusters)\n\n")
        f.write(str(model_a_results['model'].summary()))
        
        f.write("\n\n" + "-" * 80 + "\n")
        f.write("QUADRATIC TERM ANALYSIS\n")
        f.write("-" * 80 + "\n\n")
        if model_a_results['quadratic_results']:
            quad = model_a_results['quadratic_results']
            f.write(f"Quadratic Democracy (dem_sq):\n")
            f.write(f"  Coefficient: {quad['coefficient']:.6f}\n")
            f.write(f"  P-value: {quad['pvalue']:.6f}\n")
            f.write(f"  Significant: {'Yes' if quad['is_significant'] else 'No'}\n")
            f.write(f"  Positive: {'Yes' if quad['is_positive'] else 'No'}\n\n")
            f.write(f"Verdict: {model_a_results['verdict']}\n\n")
        
        # Model B Results
        f.write("=" * 80 + "\n")
        f.write("MODEL B: MODERNITY J-CURVE TEST\n")
        f.write("=" * 80 + "\n\n")
        f.write("Formula: tfr ~ v2x_libdem + modernity_index + mod_sq + female_labor_force + C(year)\n")
        f.write("Standard Errors: Cluster-robust (by country, N=161 clusters)\n\n")
        f.write(str(model_b_results['model'].summary()))
        
        f.write("\n\n" + "-" * 80 + "\n")
        f.write("QUADRATIC TERM ANALYSIS\n")
        f.write("-" * 80 + "\n\n")
        if model_b_results['quadratic_results']:
            quad = model_b_results['quadratic_results']
            f.write(f"Quadratic Modernity (mod_sq):\n")
            f.write(f"  Coefficient: {quad['coefficient']:.6f}\n")
            f.write(f"  P-value: {quad['pvalue']:.6f}\n")
            f.write(f"  Significant: {'Yes' if quad['is_significant'] else 'No'}\n")
            f.write(f"  Positive: {'Yes' if quad['is_positive'] else 'No'}\n\n")
            f.write(f"Verdict: {model_b_results['verdict']}\n\n")
        
        # Overall Summary
        f.write("=" * 80 + "\n")
        f.write("OVERALL SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model A (Democracy J-Curve): {model_a_results['verdict']}\n")
        f.write(f"Model B (Modernity J-Curve): {model_b_results['verdict']}\n\n")
        
        if model_a_results['verdict'] == "SUCCESS" and model_b_results['verdict'] == "SUCCESS":
            f.write("CONCLUSION: No J-Curve detected in either model.\n")
            f.write("The relationship between Democracy/Modernity and TFR does not\n")
            f.write("exhibit recovery at high levels. The decline is linear or\n")
            f.write("accelerating, not recovering.\n")
        elif model_a_results['verdict'] == "WARNING" or model_b_results['verdict'] == "WARNING":
            f.write("CONCLUSION: J-Curve detected in at least one model.\n")
            f.write("This suggests fertility may recover at high development levels.\n")
            f.write("Further investigation needed.\n")
    
    print(f"[OK] Results saved to {OUTPUT_FILE}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("J-CURVE TEST: FORMAL TEST FOR FERTILITY RECOVERY")
    print("=" * 80)
    print("\nTesting whether the relationship exhibits a J-curve (recovery)")
    print("at high development levels by adding quadratic terms.\n")
    
    # Load data
    df = load_data()
    
    # Filter to complete cases (N=2,989)
    df = filter_data(df)
    
    # Create Modernity Index (exactly as Script 18)
    df, pca, scaler = create_modernity_index(df)
    
    # Create quadratic terms
    df = create_quadratic_terms(df)
    
    # Run Model A: Democracy J-Curve
    model_a = run_model_a_democracy_jcurve(df)
    model_a_results = print_model_results(model_a, "MODEL A", "dem_sq")
    
    # Run Model B: Modernity J-Curve
    model_b = run_model_b_modernity_jcurve(df)
    model_b_results = print_model_results(model_b, "MODEL B", "mod_sq")
    
    # Save results
    save_results(model_a_results, model_b_results, df, pca, scaler)

    # Save Table S1 (markdown, paper format)
    save_table_s1_md(model_a, model_b, n_obs=len(df), n_clusters=df["iso3"].nunique())
    
    # Print overall summary
    print("\n" + "=" * 80)
    print("OVERALL SUMMARY")
    print("=" * 80)
    print(f"\nModel A (Democracy J-Curve): {model_a_results['verdict']}")
    print(f"Model B (Modernity J-Curve): {model_b_results['verdict']}\n")
    
    if model_a_results['verdict'] == "SUCCESS" and model_b_results['verdict'] == "SUCCESS":
        print("[OK] CONCLUSION: No J-Curve detected in either model.")
        print("  The relationship does not exhibit recovery at high levels.")
    elif model_a_results['verdict'] == "WARNING" or model_b_results['verdict'] == "WARNING":
        print("[!] CONCLUSION: J-Curve detected in at least one model.")
        print("  This suggests fertility may recover at high development levels.")
    
    print("\n" + "=" * 80)
    print("[OK] Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to: {OUTPUT_FILE}")
    print(f"Table S1 saved to: {OUTPUT_TABLE_S1}")


if __name__ == "__main__":
    main()
