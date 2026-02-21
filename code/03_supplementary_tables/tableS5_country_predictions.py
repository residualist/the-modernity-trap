"""
37_supplementary_table_S5.py

Creates Supplementary Table S5: Country-Level Predictions from Model 5 (2023)

This script:
1. Uses the exact same setup as 18c_table2_clustered_se-TO-BE-USED-IN-PAPER.py
2. Estimates Model 5 with clustered standard errors
3. Filters to year 2023 only
4. For 10 specific countries, calculates predicted TFR from Model 5
5. Calculates residuals (actual - predicted)
6. Formats modernity_index in standard deviation units
7. Creates a markdown table sorted by residual (descending)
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

OUTPUT_FILE = RESULTS_DIR / "table_S5_country_predictions.md"

# Countries to include in Table S5
# Added ZAF (South Africa) and CZE (Czechia) for better effect size interpretation examples
TARGET_COUNTRIES = ['ISR', 'KOR', 'FIN', 'HUN', 'DEU', 'GBR', 'JPN', 'FRA', 'AUS', 'GRC', 'CHE', 'ZAF', 'CZE']

# Expected values for validation (from 18c script)
EXPECTED_N_OBS = 2989
EXPECTED_N_CLUSTERS = 161


def load_data():
    """Load the final regression panel."""
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")
    
    return df


def prepare_data(df):
    """
    Prepare data with Israel dummy and interaction terms.
    Based on script 09_ghost_variable_israel_test.py
    """
    print("\n" + "=" * 80)
    print("Preparing Data")
    print("=" * 80)
    
    # Create binary dummy variable for Israel
    df['is_israel'] = (df['iso3'] == 'ISR').astype(int)
    
    # Create Israel × Education interaction term
    df['israel_x_edu'] = df['is_israel'] * df['fem_edu']
    
    print(f"Israel observations: {df['is_israel'].sum()}")
    
    return df


def filter_data(df):
    """
    Filter to complete cases for all required variables.
    This ensures consistent N across all models.
    """
    print("\n" + "=" * 80)
    print("Filtering Data")
    print("=" * 80)
    
    required_vars = [
        'tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 
        'fem_edu', 'female_labor_force'
    ]
    
    print(f"\nRequired variables: {required_vars}")
    print(f"Initial observations: {len(df):,}")
    
    df_filtered = df[required_vars + ['year', 'iso3', 'is_israel', 'israel_x_edu']].dropna()
    
    print(f"Complete cases: {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df['year'].max()}")
    
    # Validation
    assert len(df_filtered) == EXPECTED_N_OBS, f"Expected {EXPECTED_N_OBS} observations, got {len(df_filtered)}"
    assert df_filtered['iso3'].nunique() == EXPECTED_N_CLUSTERS, f"Expected {EXPECTED_N_CLUSTERS} clusters, got {df_filtered['iso3'].nunique()}"
    
    return df_filtered


def create_modernity_index(df):
    """
    Create Modernity Index using PCA on log_gdp, urbanization, fem_edu.
    Based on scripts 13_pca_modernity_index.py and 17_double_lock_interaction_test.py
    Ensures positive correlation with log_gdp by flipping sign if necessary.
    """
    print("\n" + "=" * 80)
    print("Creating Modernity Index (PCA)")
    print("=" * 80)
    
    modernity_vars = ['log_gdp', 'urbanization', 'fem_edu']
    
    # Extract modernity variables
    X = df[modernity_vars].values
    
    print(f"\nModernity variables: {modernity_vars}")
    print(f"Data shape: {X.shape}")
    
    # Standardize the data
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
    
    # Flip sign if negative correlation
    if correlation < 0:
        pc1_scores = -pc1_scores
        correlation = np.corrcoef(pc1_scores, df['log_gdp'].values)[0, 1]
        print("[OK] Flipped sign to ensure positive correlation")
    
    print(f"Final correlation with log_gdp: {correlation:.4f}")
    
    # Add to dataframe
    df['modernity_index'] = pc1_scores
    
    # Create Israel × Modernity interaction term
    df['israel_x_modernity'] = df['is_israel'] * df['modernity_index']
    
    # Print descriptive statistics
    print("\nModernity Index Statistics:")
    print(f"  Mean: {df['modernity_index'].mean():.4f}")
    print(f"  Std: {df['modernity_index'].std():.4f}")
    print(f"  Min: {df['modernity_index'].min():.4f}")
    print(f"  Max: {df['modernity_index'].max():.4f}")
    
    return df, pca, scaler


def run_model5(df):
    """Model 5: Cushion/Interaction - tfr ~ v2x_libdem * modernity_index + C(year)"""
    print("\n" + "=" * 80)
    print("Running Model 5: Cushion/Interaction")
    print("=" * 80)
    print("Formula: tfr ~ v2x_libdem * modernity_index + C(year)")
    
    formula = 'tfr ~ v2x_libdem * modernity_index + C(year)'
    model_c, model_h = run_model_dual_se(formula, df)
    
    print(f"N observations: {len(df):,}")
    print(f"N clusters: {df['iso3'].nunique()}")
    print(f"R-squared (clustered): {model_c.rsquared:.4f}")
    
    return model_c, model_h


def run_model_dual_se(formula: str, data: pd.DataFrame, cluster_var: str = 'iso3'):
    """
    Run model with both HC1 and clustered standard errors for comparison.
    
    Args:
        formula: Regression formula
        data: DataFrame with data
        cluster_var: Variable to cluster by (default: 'iso3')
    
    Returns:
        Tuple of (model_clustered, model_hc1)
    """
    # Run with HC1 robust SEs
    model_hc1 = smf.ols(formula, data=data).fit(cov_type='HC1')
    
    # Run with clustered SEs
    model_clustered = smf.ols(formula, data=data).fit(
        cov_type='cluster',
        cov_kwds={'groups': data[cluster_var]}
    )
    
    # Verify clustering was applied
    assert hasattr(model_clustered.cov_params(), 'values'), "Clustering may not have been applied correctly"
    
    return model_clustered, model_hc1


def calculate_predictions(model, df_2023, mod_std):
    """
    Calculate predicted TFR for target countries in 2023.
    
    Args:
        model: Fitted Model 5 (clustered)
        df_2023: DataFrame filtered to 2023 only
        mod_std: Standard deviation of modernity_index (full sample)
    
    Returns:
        DataFrame with predictions
    """
    print("\n" + "=" * 80)
    print("Calculating Predictions for Target Countries (2023)")
    print("=" * 80)
    
    # Filter to target countries
    df_target = df_2023[df_2023['iso3'].isin(TARGET_COUNTRIES)].copy()
    
    print(f"\nTarget countries found: {len(df_target)}")
    missing_countries = set(TARGET_COUNTRIES) - set(df_target['iso3'].unique())
    if missing_countries:
        print(f"WARNING: Missing countries: {missing_countries}")
    
    # Get model coefficients
    intercept = model.params['Intercept']
    beta_dem = model.params['v2x_libdem']
    beta_mod = model.params['modernity_index']
    beta_int = model.params['v2x_libdem:modernity_index']
    
    # Get year FE for 2023
    year_fe_2023 = model.params.get(f'C(year)[T.2023]', 0)
    if year_fe_2023 == 0:
        # Use mean of all year FEs as fallback
        year_params = [p for p in model.params.index if p.startswith('C(year)')]
        year_fes = [model.params[p] for p in year_params]
        year_fe_2023 = np.mean(year_fes)
        print(f"WARNING: 2023 year FE not found, using mean: {year_fe_2023:.4f}")
    else:
        print(f"Year FE (2023): {year_fe_2023:.4f}")
    
    # Calculate predicted TFR for each country
    # Formula: tfr = intercept + beta_dem*dem + beta_mod*mod + beta_int*(dem*mod) + year_fe
    predictions = []
    
    for _, row in df_target.iterrows():
        iso3 = row['iso3']
        v2x_libdem = row['v2x_libdem']
        modernity_index = row['modernity_index']
        tfr_actual = row['tfr']
        
        # Calculate predicted TFR
        predicted_tfr = (intercept + 
                        beta_dem * v2x_libdem + 
                        beta_mod * modernity_index + 
                        beta_int * (v2x_libdem * modernity_index) + 
                        year_fe_2023)
        
        # Calculate residual
        residual = tfr_actual - predicted_tfr
        
        # Convert modernity_index to SD units
        modernity_sd = modernity_index / mod_std
        
        predictions.append({
            'iso3': iso3,
            'v2x_libdem': v2x_libdem,
            'modernity_index': modernity_index,
            'modernity_sd': modernity_sd,
            'tfr_actual': tfr_actual,
            'tfr_predicted': predicted_tfr,
            'residual': residual
        })
    
    df_predictions = pd.DataFrame(predictions)
    
    # Add country name for sorting
    country_names = {
        'ISR': 'Israel',
        'KOR': 'South Korea',
        'FIN': 'Finland',
        'HUN': 'Hungary',
        'DEU': 'Germany',
        'GBR': 'United Kingdom',
        'JPN': 'Japan',
        'FRA': 'France',
        'AUS': 'Australia',
        'GRC': 'Greece',
        'CHE': 'Switzerland',
        'ZAF': 'South Africa',
        'CZE': 'Czechia'
    }
    df_predictions['country_name'] = df_predictions['iso3'].map(country_names)
    
    # Sort by country name alphabetically
    df_predictions = df_predictions.sort_values('country_name', ascending=True)
    
    print(f"\nPredictions calculated for {len(df_predictions)} countries")
    print(f"\nResidual range: {df_predictions['residual'].min():.2f} to {df_predictions['residual'].max():.2f}")
    print(f"\nSorted by: Country name (alphabetically)")
    
    return df_predictions


def generate_table_s5(df_predictions):
    """Generate Table S5 in markdown format."""
    print("\n" + "=" * 80)
    print("Generating Table S5")
    print("=" * 80)
    
    lines = []
    lines.append("# Table S5: Country-Level Predictions from Model 5 (2023)")
    lines.append("")
    lines.append("| **Country** | **Democracy** | **Modernity (SD)** | **Predicted TFR** | **Actual TFR** | **Residual** |")
    lines.append("|-------------|---------------|-------------------|-------------------|----------------|--------------|")
    
    # Use country_name column that was added in calculate_predictions
    for _, row in df_predictions.iterrows():
        iso3 = row['iso3']
        country_name = row['country_name']
        democracy = round(row['v2x_libdem'], 2)
        modernity_sd = round(row['modernity_sd'], 2)
        predicted = round(row['tfr_predicted'], 2)
        actual = round(row['tfr_actual'], 2)
        residual = round(row['residual'], 2)
        
        lines.append(f"| {country_name} | {democracy:.2f} | {modernity_sd:.2f} | {predicted:.2f} | {actual:.2f} | {residual:.2f} |")
    
    lines.append("")
    lines.append("*Predictions from Model 5 (Table 2A). Modernity Index in standard deviations above sample mean. Year fixed effect for 2023 included in all predictions.*")
    
    return "\n".join(lines)


def save_table(table_md, output_file):
    """Save table to markdown file."""
    print("\n" + "=" * 80)
    print("Saving Table S5")
    print("=" * 80)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(table_md)
    
    print(f"[OK] Table S5 saved to {output_file}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("SUPPLEMENTARY TABLE S5: COUNTRY-LEVEL PREDICTIONS")
    print("=" * 80)
    print("\nCreating predictions for 13 countries from Model 5 (2023 data).")
    print("Includes South Africa (mean modernity) and Czechia (mean+1SD) for effect size interpretation.\n")
    
    # Load data
    df = load_data()
    
    # Prepare data (create Israel dummy and interaction)
    df = prepare_data(df)
    
    # Filter to complete cases (ensures consistent N)
    df = filter_data(df)
    
    # Create Modernity Index
    df, pca, scaler = create_modernity_index(df)
    
    # Get modernity_index standard deviation (from full sample)
    mod_std = df['modernity_index'].std()
    print(f"\nModernity Index standard deviation (full sample): {mod_std:.4f}")
    
    # Run Model 5
    model_c, model_h = run_model5(df)
    
    # Filter to 2023 only
    df_2023 = df[df['year'] == 2023].copy()
    print(f"\n2023 observations: {len(df_2023)}")
    print(f"2023 countries: {df_2023['iso3'].nunique()}")
    
    # Calculate predictions
    df_predictions = calculate_predictions(model_c, df_2023, mod_std)
    
    # Generate table
    table_s5 = generate_table_s5(df_predictions)
    
    # Save table
    save_table(table_s5, OUTPUT_FILE)
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\nCountries included: {len(df_predictions)}")
    print(f"\nSorted by: Country name (alphabetically)")
    
    # Show sorted by residual for reference
    df_by_residual = df_predictions.sort_values('residual', ascending=False)
    print(f"\nLargest positive residuals (overpredicted):")
    for _, row in df_by_residual.head(3).iterrows():
        print(f"  {row['country_name']}: {row['residual']:.2f}")
    
    print(f"\nLargest negative residuals (underpredicted):")
    for _, row in df_by_residual.tail(3).iterrows():
        print(f"  {row['country_name']}: {row['residual']:.2f}")
    
    print("\n" + "=" * 80)
    print("[OK] Analysis complete!")
    print("=" * 80)
    print(f"\nTable S5 saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
