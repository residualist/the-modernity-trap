"""
28A_petro_robustness_clustered_se.py

Petro-State Robustness Check with Clustered Standard Errors
Verifies Table 4 claims and recalculates with clustered SEs (consistent with main analysis).

This addresses the issue: Table 4 currently uses HC1 robust SEs, but should use
cluster-robust SEs for consistency with Table 2 (Model 5).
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

OUTPUT_FILE = RESULTS_DIR / "petro_robustness_clustered_se_results.txt"
OUTPUT_TABLE = RESULTS_DIR / "table_S4_petro_states_clustered.md"

# Petro-States (Rentier States) ISO3 codes
# Note: BRN (Brunei) is included in some lists but may not be in dataset
PETRO_STATES = ['SAU', 'QAT', 'ARE', 'KWT', 'OMN', 'BHR', 'RUS', 'GAB', 'GNQ', 'BRN']

# Expected values from Table 4 (HC1 SEs)
EXPECTED_VALUES = {
    'democracy_coef': -0.20,
    'democracy_pval': 0.058,
    'modernity_coef': -1.03,
    'modernity_pval': 0.001,  # < 0.001
    'interaction_coef': 0.65,
    'interaction_pval': 0.001,  # < 0.001
    'petro_coef': 1.46,
    'petro_pval': 0.001,  # < 0.001
    'r_squared': 0.684,
    'n_obs': 2989
}


def load_data():
    """Load the final regression panel."""
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")
    print(f"Unique countries: {df['iso3'].nunique()}")
    
    return df


def create_petro_dummy(df):
    """Create is_petro dummy variable for Petro-States."""
    print("\n" + "=" * 80)
    print("Creating Petro-State Dummy Variable")
    print("=" * 80)
    
    df['is_petro'] = df['iso3'].isin(PETRO_STATES).astype(int)
    
    petro_count = df['is_petro'].sum()
    petro_countries = df[df['is_petro'] == 1]['iso3'].unique()
    
    print(f"\nPetro-States identified: {petro_count:,} observations")
    print(f"Petro-State countries: {', '.join(sorted(petro_countries))}")
    
    # Show which countries are actually in the dataset
    petro_in_dataset = [s for s in PETRO_STATES if s in df['iso3'].values]
    petro_not_in_dataset = [s for s in PETRO_STATES if s not in df['iso3'].values]
    
    if petro_not_in_dataset:
        print(f"\nPetro-States NOT in dataset: {', '.join(petro_not_in_dataset)}")
    
    return df


def prepare_data(df):
    """Prepare data with Israel dummy (for consistency with main analysis)."""
    df['is_israel'] = (df['iso3'] == 'ISR').astype(int)
    df['israel_x_edu'] = df['is_israel'] * df['fem_edu']
    return df


def filter_data(df):
    """
    Filter to complete cases for all required variables.
    Must match filter_data() in 18c_table2_clustered_se-TO-BE-USED-IN-PAPER.py for consistent N=2,989.
    """
    print("\n" + "=" * 80)
    print("Filtering Data (Complete Cases)")
    print("=" * 80)
    
    required_vars = [
        'tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 
        'fem_edu', 'female_labor_force'
    ]
    
    print(f"\nRequired variables: {required_vars}")
    print(f"Initial observations: {len(df):,}")
    
    df_filtered = df[required_vars + ['year', 'iso3', 'is_israel', 'israel_x_edu', 'is_petro']].dropna(subset=required_vars)
    
    print(f"Complete cases: {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")
    
    # Check Petro-States in final sample
    petro_in_sample = df_filtered['is_petro'].sum()
    petro_countries_in_sample = df_filtered[df_filtered['is_petro'] == 1]['iso3'].unique()
    print(f"\nPetro-States in final sample: {petro_in_sample:,} observations")
    print(f"Petro-State countries in sample: {', '.join(sorted(petro_countries_in_sample))}")
    
    return df_filtered


def create_modernity_index(df):
    """
    Create Modernity Index using PCA on log_gdp, urbanization, fem_edu.
    Exactly matches create_modernity_index() in 18c_table2_clustered_se-TO-BE-USED-IN-PAPER.py.
    """
    print("\n" + "=" * 80)
    print("Creating Modernity Index (PCA)")
    print("=" * 80)
    
    modernity_vars = ['log_gdp', 'urbanization', 'fem_edu']
    
    X = df[modernity_vars].values
    
    print(f"\nModernity variables: {modernity_vars}")
    print(f"Data shape: {X.shape}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("\n[OK] Data standardized (Mean=0, Variance=1)")
    
    pca = PCA(n_components=1)
    pc1_scores = pca.fit_transform(X_scaled).flatten()
    
    explained_variance = pca.explained_variance_ratio_[0]
    print(f"\nPCA Results:")
    print(f"  Explained variance (PC1): {explained_variance:.4f} ({explained_variance*100:.2f}%)")
    print(f"  PC1 loadings: {pca.components_[0]}")
    
    correlation = np.corrcoef(pc1_scores, df['log_gdp'].values)[0, 1]
    print(f"\nInitial correlation with log_gdp: {correlation:.4f}")
    
    if correlation < 0:
        pc1_scores = -pc1_scores
        correlation = np.corrcoef(pc1_scores, df['log_gdp'].values)[0, 1]
        print("[OK] Flipped sign to ensure positive correlation")
    
    print(f"Final correlation with log_gdp: {correlation:.4f}")
    
    df['modernity_index'] = pc1_scores
    
    print("\nModernity Index Statistics:")
    print(f"  Mean: {df['modernity_index'].mean():.4f}")
    print(f"  Std: {df['modernity_index'].std():.4f}")
    print(f"  Min: {df['modernity_index'].min():.4f}")
    print(f"  Max: {df['modernity_index'].max():.4f}")
    
    return df, pca, scaler


def run_petro_model_dual_se(df):
    """
    Run Petro-State robustness model with BOTH HC1 and clustered SEs.
    Model: tfr ~ v2x_libdem * modernity_index + is_petro + C(year)
    """
    print("\n" + "=" * 80)
    print("Running Petro-State Robustness Model")
    print("=" * 80)
    
    print("\nModel specification:")
    print("  TFR ~ v2x_libdem * modernity_index + is_petro + C(year)")
    print("  (Democracy × Modernity Index interaction + Petro dummy + Year FE)")
    
    formula = 'tfr ~ v2x_libdem * modernity_index + is_petro + C(year)'
    
    # Run with HC1 robust SEs (for comparison with Table 4)
    print(f"\nRunning with HC1 robust standard errors (for comparison)...")
    model_hc1 = smf.ols(formula, data=df).fit(cov_type='HC1')
    
    # Run with clustered SEs (correct method for panel data)
    print(f"Running with clustered standard errors (correct method)...")
    model_clustered = smf.ols(formula, data=df).fit(
        cov_type='cluster',
        cov_kwds={'groups': df['iso3']}
    )
    
    return model_hc1, model_clustered


def extract_results(model_hc1, model_clustered, df):
    """Extract key coefficients and p-values from both models."""
    print("\n" + "=" * 80)
    print("KEY RESULTS COMPARISON")
    print("=" * 80)
    
    # Key variables
    key_vars = {
        'v2x_libdem': 'Liberal Democracy',
        'modernity_index': 'Modernity Index (PCA)',
        'v2x_libdem:modernity_index': 'Interaction (Dem x Modernity)',
        'is_petro': 'Petro-State Dummy'
    }
    
    print(f"\n{'Variable':<35} {'HC1 Coef':<12} {'HC1 P':<12} {'Clustered Coef':<15} {'Clustered P':<15} {'SE Increase':<15}")
    print("-" * 110)
    
    results = {}
    
    for var_key, var_label in key_vars.items():
        if var_key in model_hc1.params.index and var_key in model_clustered.params.index:
            coef_hc1 = model_hc1.params[var_key]
            pval_hc1 = model_hc1.pvalues[var_key]
            se_hc1 = model_hc1.bse[var_key]
            
            coef_clustered = model_clustered.params[var_key]
            pval_clustered = model_clustered.pvalues[var_key]
            se_clustered = model_clustered.bse[var_key]
            
            se_increase = ((se_clustered - se_hc1) / se_hc1 * 100) if se_hc1 > 0 else 0
            
            print(f"{var_label:<35} {coef_hc1:<12.4f} {pval_hc1:<12.4f} {coef_clustered:<15.4f} {pval_clustered:<15.4f} {se_increase:<15.1f}%")
            
            results[var_key] = {
                'coef_hc1': coef_hc1,
                'pval_hc1': pval_hc1,
                'se_hc1': se_hc1,
                'coef_clustered': coef_clustered,
                'pval_clustered': pval_clustered,
                'se_clustered': se_clustered,
                'se_increase_pct': se_increase
            }
    
    # Model statistics
    print(f"\nModel Statistics:")
    print(f"  R-squared (HC1): {model_hc1.rsquared:.4f}")
    print(f"  R-squared (Clustered): {model_clustered.rsquared:.4f}")
    print(f"  Observations: {model_hc1.nobs:,}")
    print(f"  Countries (clusters): {df['iso3'].nunique()}")
    
    results['r_squared'] = model_clustered.rsquared
    results['n_obs'] = model_clustered.nobs
    results['n_clusters'] = df['iso3'].nunique()
    
    return results


def verify_claims(results, expected_values):
    """Verify claims against expected values from Table 4."""
    print("\n" + "=" * 80)
    print("VERIFYING CLAIMS AGAINST TABLE 4")
    print("=" * 80)
    
    claims = []
    
    # Claim 1: Liberal Democracy
    dem_coef = results['v2x_libdem']['coef_clustered']
    dem_pval = results['v2x_libdem']['pval_clustered']
    expected_coef = expected_values['democracy_coef']
    expected_pval = expected_values['democracy_pval']
    
    print(f"\nClaim 1: 'Liberal Democracy: beta=-0.20, p=0.058'")
    print(f"  Actual (clustered): beta={dem_coef:.4f}, p={dem_pval:.4f}")
    print(f"  Expected (HC1): beta={expected_coef:.4f}, p={expected_pval:.4f}")
    match_coef = abs(dem_coef - expected_coef) < 0.05
    match_pval = abs(dem_pval - expected_pval) < 0.01
    print(f"  Match: Coefficient={'YES' if match_coef else 'NO'}, P-value={'YES' if match_pval else 'NO'}")
    claims.append(('Liberal Democracy', match_coef, match_pval))
    
    # Claim 2: Modernity Index
    mod_coef = results['modernity_index']['coef_clustered']
    mod_pval = results['modernity_index']['pval_clustered']
    expected_coef = expected_values['modernity_coef']
    
    print(f"\nClaim 2: 'Modernity Index: beta=-1.03, p<0.001'")
    print(f"  Actual (clustered): beta={mod_coef:.4f}, p={mod_pval:.6f}")
    print(f"  Expected (HC1): beta={expected_coef:.4f}, p<0.001")
    match_coef = abs(mod_coef - expected_coef) < 0.05
    match_pval = mod_pval < 0.001
    print(f"  Match: Coefficient={'YES' if match_coef else 'NO'}, P-value={'YES' if match_pval else 'NO'}")
    claims.append(('Modernity Index', match_coef, match_pval))
    
    # Claim 3: Interaction
    int_coef = results['v2x_libdem:modernity_index']['coef_clustered']
    int_pval = results['v2x_libdem:modernity_index']['pval_clustered']
    expected_coef = expected_values['interaction_coef']
    
    print(f"\nClaim 3: 'Interaction: beta=+0.65, p<0.001'")
    print(f"  Actual (clustered): beta={int_coef:.4f}, p={int_pval:.6f}")
    print(f"  Expected (HC1): beta={expected_coef:.4f}, p<0.001")
    match_coef = abs(int_coef - expected_coef) < 0.05
    match_pval = int_pval < 0.001
    print(f"  Match: Coefficient={'YES' if match_coef else 'NO'}, P-value={'YES' if match_pval else 'NO'}")
    claims.append(('Interaction', match_coef, match_pval))
    
    # Claim 4: Petro-State Dummy
    petro_coef = results['is_petro']['coef_clustered']
    petro_pval = results['is_petro']['pval_clustered']
    expected_coef = expected_values['petro_coef']
    
    print(f"\nClaim 4: 'Petro-State Dummy: beta=+1.46, p<0.001'")
    print(f"  Actual (clustered): beta={petro_coef:.4f}, p={petro_pval:.6f}")
    print(f"  Expected (HC1): beta={expected_coef:.4f}, p<0.001")
    match_coef = abs(petro_coef - expected_coef) < 0.1
    match_pval = petro_pval < 0.001
    print(f"  Match: Coefficient={'YES' if match_coef else 'NO'}, P-value={'YES' if match_pval else 'NO'}")
    claims.append(('Petro-State Dummy', match_coef, match_pval))
    
    # Claim 5: R-squared
    r_sq = results['r_squared']
    expected_r_sq = expected_values['r_squared']
    
    print(f"\nClaim 5: 'R²=0.684'")
    print(f"  Actual: {r_sq:.4f}")
    print(f"  Expected: {expected_r_sq:.4f}")
    match_r_sq = abs(r_sq - expected_r_sq) < 0.01
    print(f"  Match: {'YES' if match_r_sq else 'NO'}")
    claims.append(('R-squared', match_r_sq, True))
    
    # Claim 6: Observations
    n_obs = results['n_obs']
    expected_n = expected_values['n_obs']
    
    print(f"\nClaim 6: 'N=2,989 observations'")
    print(f"  Actual: {n_obs:,}")
    print(f"  Expected: {expected_n:,}")
    match_n = n_obs == expected_n
    print(f"  Match: {'YES' if match_n else 'NO'}")
    claims.append(('Observations', match_n, True))
    
    return claims


def generate_table4_markdown(results):
    """Generate Table 4 in markdown format with clustered SEs."""
    print("\n" + "=" * 80)
    print("Generating Table S4 (Clustered SEs)")
    print("=" * 80)
    
    lines = []
    lines.append("# Table S4: Robustness Check with Petro-States Included")
    lines.append("")
    lines.append("**Country-clustered standard errors (consistent with Table 2).**")
    lines.append("")
    lines.append("| **Variable** | **Coefficient (SE)** | **P-Value** |")
    lines.append("|--------------|---------------------|-------------|")
    
    # Format function: coef***<br>(SE) for consistency with Table 2A
    def format_coef_se(coef, se, pval, decimals=2):
        if pval < 0.001:
            stars = "***"
            pval_str = "< 0.001"
        elif pval < 0.01:
            stars = "**"
            pval_str = f"{pval:.3f}"
        elif pval < 0.05:
            stars = "*"
            pval_str = f"{pval:.3f}"
        else:
            stars = ""
            pval_str = f"{pval:.3f}"
        return f"{coef:.{decimals}f}{stars}<br>({se:.{decimals}f})", pval_str
    
    # Liberal Democracy
    dem_cell, dem_pval_str = format_coef_se(
        results['v2x_libdem']['coef_clustered'],
        results['v2x_libdem']['se_clustered'],
        results['v2x_libdem']['pval_clustered']
    )
    lines.append(f"| **Liberal Democracy** | {dem_cell} | {dem_pval_str} |")
    
    # Modernity Index
    mod_cell, mod_pval_str = format_coef_se(
        results['modernity_index']['coef_clustered'],
        results['modernity_index']['se_clustered'],
        results['modernity_index']['pval_clustered']
    )
    lines.append(f"| **Modernity Index (PCA)** | {mod_cell} | {mod_pval_str} |")
    
    # Interaction
    int_cell, int_pval_str = format_coef_se(
        results['v2x_libdem:modernity_index']['coef_clustered'],
        results['v2x_libdem:modernity_index']['se_clustered'],
        results['v2x_libdem:modernity_index']['pval_clustered']
    )
    lines.append(f"| **Interaction (Dem x Modernity)** | {int_cell} | {int_pval_str} |")
    
    # Petro-State Dummy
    petro_cell, petro_pval_str = format_coef_se(
        results['is_petro']['coef_clustered'],
        results['is_petro']['se_clustered'],
        results['is_petro']['pval_clustered']
    )
    lines.append(f"| **Petro-State Dummy** | {petro_cell} | {petro_pval_str} |")
    
    # Controls
    lines.append(f"| **Controls** | Included | |")
    
    # R-squared
    lines.append(f"| **$R^2$** | {results['r_squared']:.3f} | |")
    
    # Observations (integer format, not float)
    lines.append(f"| **Observations (N)** | {int(results['n_obs']):,} | |")
    
    # Clusters
    lines.append(f"| **Clusters (Countries)** | {results['n_clusters']} | |")
    
    # Notes
    lines.append("")
    lines.append("*Note: Standard errors clustered by country (N=161 clusters) to account for within-country correlation over time. Year fixed effects included. The Petro-State dummy includes Bahrain, Gabon, Equatorial Guinea, Kuwait, Oman, Qatar, Russia, Saudi Arabia, and the United Arab Emirates.*")
    lines.append("")
    lines.append("\\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001")
    
    return "\n".join(lines)


def save_results(model_hc1, model_clustered, results, claims, table4_md, df):
    """Save all results to files."""
    print("\n" + "=" * 80)
    print("Saving Results")
    print("=" * 80)
    
    # Save detailed results
    with open(OUTPUT_FILE, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PETRO-STATE ROBUSTNESS CHECK (CLUSTERED STANDARD ERRORS)\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("This analysis verifies Table 4 claims and recalculates with\n")
        f.write("cluster-robust standard errors (consistent with Table 2).\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("FULL MODEL SUMMARY (CLUSTERED SEs)\n")
        f.write("=" * 80 + "\n\n")
        f.write(str(model_clustered.summary()))
        
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("COMPARISON: HC1 vs CLUSTERED SEs\n")
        f.write("=" * 80 + "\n\n")
        
        for var_key in ['v2x_libdem', 'modernity_index', 'v2x_libdem:modernity_index', 'is_petro']:
            if var_key in results:
                r = results[var_key]
                f.write(f"{var_key}:\n")
                f.write(f"  Coefficient: {r['coef_clustered']:.6f} (HC1: {r['coef_hc1']:.6f})\n")
                f.write(f"  SE (clustered): {r['se_clustered']:.4f} (HC1: {r['se_hc1']:.4f})\n")
                f.write(f"  P-value (clustered): {r['pval_clustered']:.6f} (HC1: {r['pval_hc1']:.6f})\n")
                f.write(f"  SE increase: {r['se_increase_pct']:.1f}%\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("VERIFICATION SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        for claim_name, match_coef, match_pval in claims:
            status = "PASS" if (match_coef and match_pval) else "FAIL"
            f.write(f"{claim_name}: {status}\n")
    
    print(f"[OK] Detailed results saved to {OUTPUT_FILE}")
    
    # Save Table S4 markdown (UTF-8 for special chars)
    with open(OUTPUT_TABLE, 'w', encoding='utf-8') as f:
        f.write(table4_md)
    
    print(f"[OK] Table S4 saved to {OUTPUT_TABLE}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("PETRO-STATE ROBUSTNESS CHECK (CLUSTERED STANDARD ERRORS)")
    print("=" * 80)
    print("\nVerifying Table 4 claims and recalculating with clustered SEs")
    print("for consistency with Table 2 (Model 5).\n")
    
    # Load data
    df = load_data()
    
    # Create Petro-State dummy
    df = create_petro_dummy(df)
    
    # Prepare data
    df = prepare_data(df)
    
    # Filter data
    df_filtered = filter_data(df)
    
    # Create Modernity Index
    df_filtered, pca, scaler = create_modernity_index(df_filtered)
    
    # Run model with both SE types
    model_hc1, model_clustered = run_petro_model_dual_se(df_filtered)
    
    # Print full model summaries
    print("\n" + "=" * 80)
    print("FULL MODEL SUMMARY (HC1 SEs)")
    print("=" * 80)
    print(model_hc1.summary())
    
    print("\n" + "=" * 80)
    print("FULL MODEL SUMMARY (CLUSTERED SEs)")
    print("=" * 80)
    print(model_clustered.summary())
    
    # Extract results
    results = extract_results(model_hc1, model_clustered, df_filtered)
    
    # Verify claims
    claims = verify_claims(results, EXPECTED_VALUES)
    
    # Generate Table 4
    table4_md = generate_table4_markdown(results)
    
    # Save results
    save_results(model_hc1, model_clustered, results, claims, table4_md, df_filtered)
    
    print("\n" + "=" * 80)
    print("[OK] Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to:")
    print(f"  - Detailed results: {OUTPUT_FILE}")
    print(f"  - Table S4: {OUTPUT_TABLE}")


if __name__ == "__main__":
    main()
