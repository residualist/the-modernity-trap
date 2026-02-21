#!/usr/bin/env python3
"""
18e_final_analysis_modernity.py

Final analysis using high-quality Wittgenstein Centre (WIC) data.

This script:
1. Loads final_regression_panel_v3.csv (with WIC data and interpolation)
2. Uses tfr_final and fem_edu_final (WIC data preferred, fallback to World Bank)
3. Recalculates Modernity Index using PCA on log_gdp, urbanization, fem_edu_final
4. Runs regression models with country-clustered standard errors
5. Outputs clean summary table and saves results

MODELS:
- M1 (Naive): tfr_final ~ v2x_libdem
- M2 (Wealth): tfr_final ~ v2x_libdem + log_gdp
- M3 (Latent Driver): tfr_final ~ v2x_libdem + fem_edu_final + log_gdp + urbanization + female_labor_force + C(year)
- M4 (Double Lock): tfr_final ~ v2x_libdem + modernity_index + female_labor_force + C(year)
- M5 (Cushion/Interaction): tfr_final ~ v2x_libdem * modernity_index + C(year)

OUTPUTS:
- results/table_final_modernity.csv (detailed CSV with all coefficients)
- results/results.md (comprehensive markdown document with formatted tables)
- Console summary with coefficients, SEs, p-values, and "Democracy Cushion" effect
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Configuration (release: paths relative to release root)
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# WIC panel: prefer data/WIG_final_regression_panel_v3.csv (release) or results/final_regression_panel_v3.csv (from merge_panel)
INPUT_FILE = DATA_DIR / "WIG_final_regression_panel_v3.csv"
if not INPUT_FILE.exists():
    INPUT_FILE = RESULTS_DIR / "final_regression_panel_v3.csv"
OUTPUT_TABLE = RESULTS_DIR / "table_final_modernity.csv"
OUTPUT_MARKDOWN = RESULTS_DIR / "table_final_modernity.md"


def load_data() -> pd.DataFrame:
    """Load the final regression panel v3 with WIC data."""
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)
    
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")
    print(f"Unique countries: {df['iso3'].nunique()}")
    
    return df


def filter_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to complete cases for all required variables.
    """
    print("\n" + "=" * 80)
    print("Filtering Data")
    print("=" * 80)
    
    # Required variables for analysis
    required_vars = [
        'tfr_final', 'fem_edu_final', 'v2x_libdem', 
        'log_gdp', 'urbanization', 'female_labor_force'
    ]
    
    print(f"\nRequired variables: {required_vars}")
    print(f"Initial observations: {len(df):,}")
    
    # Check which variables exist
    missing_vars = [v for v in required_vars if v not in df.columns]
    if missing_vars:
        print(f"WARNING: Missing variables: {missing_vars}")
        required_vars = [v for v in required_vars if v in df.columns]
    
    # Filter to complete cases
    df_filtered = df[required_vars + ['year', 'iso3']].dropna()
    
    print(f"Complete cases: {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")
    
    # Report data coverage
    print("\nData Coverage:")
    print(f"  tfr_final: {df_filtered['tfr_final'].notna().sum():,} ({100*df_filtered['tfr_final'].notna().sum()/len(df_filtered):.1f}%)")
    print(f"  fem_edu_final: {df_filtered['fem_edu_final'].notna().sum():,} ({100*df_filtered['fem_edu_final'].notna().sum()/len(df_filtered):.1f}%)")
    print(f"  v2x_libdem: {df_filtered['v2x_libdem'].notna().sum():,} ({100*df_filtered['v2x_libdem'].notna().sum()/len(df_filtered):.1f}%)")
    
    return df_filtered


def create_modernity_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Modernity Index using PCA on log_gdp, urbanization, fem_edu_final.
    
    The Modernity Index is the first principal component of these three variables,
    standardized and flipped to ensure positive correlation with log_gdp.
    """
    print("\n" + "=" * 80)
    print("Creating Modernity Index (PCA)")
    print("=" * 80)
    
    modernity_vars = ['log_gdp', 'urbanization', 'fem_edu_final']
    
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
    print(f"  PC1 loadings:")
    for i, var in enumerate(modernity_vars):
        print(f"    {var}: {pca.components_[0][i]:.4f}")
    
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
    
    # Print descriptive statistics
    print("\nModernity Index Statistics:")
    print(f"  Mean: {df['modernity_index'].mean():.4f}")
    print(f"  Std: {df['modernity_index'].std():.4f}")
    print(f"  Min: {df['modernity_index'].min():.4f}")
    print(f"  Max: {df['modernity_index'].max():.4f}")
    
    return df


def run_model_clustered(formula: str, data: pd.DataFrame, model_name: str) -> object:
    """
    Run regression model with country-clustered standard errors.
    
    Args:
        formula: Regression formula
        data: DataFrame with data
        model_name: Name of the model (for printing)
    
    Returns:
        Fitted model with clustered standard errors
    """
    print("\n" + "=" * 80)
    print(f"Running {model_name}")
    print("=" * 80)
    print(f"Formula: {formula}")
    
    # Run with clustered SEs
    model = smf.ols(formula, data=data).fit(
        cov_type='cluster',
        cov_kwds={'groups': data['iso3']}
    )
    
    print(f"N observations: {len(data):,}")
    print(f"N clusters (countries): {data['iso3'].nunique()}")
    print(f"R-squared: {model.rsquared:.4f}")
    
    return model


def format_coefficient(coef: float, se: float, pval: float, decimals: int = 3) -> str:
    """
    Format coefficient with significance stars.
    """
    # Determine significance stars
    if pval < 0.001:
        stars = "***"
    elif pval < 0.01:
        stars = "**"
    elif pval < 0.05:
        stars = "*"
    else:
        stars = ""
    
    return f"{coef:.{decimals}f}{stars}"


def format_coefficient_markdown(coef: float, se: float, pval: float, decimals: int = 3) -> str:
    """
    Format coefficient for markdown table: coef***<br>(se)
    """
    # Determine significance stars
    if pval < 0.001:
        stars = "***"
    elif pval < 0.01:
        stars = "**"
    elif pval < 0.05:
        stars = "*"
    else:
        stars = ""
    
    # Add warning for marginal significance
    if 0.01 < pval < 0.05:
        stars = stars + "⚠"
    
    # Format: coefficient***<br>(SE) for markdown table
    return f"{coef:.{decimals}f}{stars}<br>({se:.{decimals}f})"


def print_model_summary(model, model_name: str):
    """Print clean summary of model results."""
    print(f"\n{model_name} Results:")
    print("-" * 80)
    print(f"{'Variable':<30} {'Coefficient':<15} {'Std.Err':<12} {'P-value':<10}")
    print("-" * 80)
    
    for var in model.params.index:
        coef = model.params[var]
        se = model.bse[var]
        pval = model.pvalues[var]
        formatted_coef = format_coefficient(coef, se, pval)
        print(f"{var:<30} {formatted_coef:<15} {se:>11.4f} {pval:>9.4f}")
    
    print("-" * 80)
    print(f"R-squared: {model.rsquared:.4f}")
    print(f"Observations: {model.nobs:,}")
    print(f"Clusters: {model.cov_params().shape[0] if hasattr(model.cov_params(), 'shape') else 'N/A'}")


def calculate_democracy_cushion(model_interaction):
    """
    Calculate the "Democracy Cushion" effect size.
    
    The Democracy Cushion is the interaction effect: how much democracy
    moderates the negative impact of modernity on fertility.
    
    Interpretation: At mean democracy level, a 1-unit increase in modernity
    reduces TFR by (modernity_coef + interaction_coef * mean_democracy).
    """
    if 'modernity_index:v2x_libdem' not in model_interaction.params.index:
        if 'v2x_libdem:modernity_index' in model_interaction.params.index:
            interaction_var = 'v2x_libdem:modernity_index'
        else:
            return None
    else:
        interaction_var = 'modernity_index:v2x_libdem'
    
    interaction_coef = model_interaction.params[interaction_var]
    interaction_se = model_interaction.bse[interaction_var]
    interaction_pval = model_interaction.pvalues[interaction_var]
    
    # Calculate at different democracy levels
    # Mean democracy in the sample
    mean_democracy = model_interaction.model.data.orig_exog['v2x_libdem'].mean()
    
    # Effect at mean democracy
    modernity_coef = model_interaction.params['modernity_index']
    effect_at_mean = modernity_coef + interaction_coef * mean_democracy
    
    print("\n" + "=" * 80)
    print("Democracy Cushion Effect")
    print("=" * 80)
    print(f"Interaction coefficient (Democracy × Modernity): {interaction_coef:.4f}")
    print(f"  Standard Error: {interaction_se:.4f}")
    print(f"  P-value: {interaction_pval:.4f}")
    print(f"\nMean Democracy Level: {mean_democracy:.4f}")
    print(f"\nEffect of Modernity on TFR:")
    print(f"  At mean democracy: {effect_at_mean:.4f}")
    print(f"  At low democracy (0.0): {modernity_coef:.4f}")
    print(f"  At high democracy (1.0): {modernity_coef + interaction_coef:.4f}")
    print(f"\nInterpretation: A 1-unit increase in Modernity Index reduces TFR by:")
    print(f"  - {abs(effect_at_mean):.4f} at mean democracy level")
    print(f"  - {abs(modernity_coef):.4f} in non-democratic countries")
    print(f"  - {abs(modernity_coef + interaction_coef):.4f} in fully democratic countries")
    
    return {
        'interaction_coef': interaction_coef,
        'interaction_se': interaction_se,
        'interaction_pval': interaction_pval,
        'effect_at_mean': effect_at_mean,
        'effect_at_low': modernity_coef,
        'effect_at_high': modernity_coef + interaction_coef
    }


def generate_results_table(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate clean results table for saving to CSV.
    """
    results = []
    
    for model_name, model in models.items():
        for var in model.params.index:
            results.append({
                'Model': model_name,
                'Variable': var,
                'Coefficient': model.params[var],
                'Std_Error': model.bse[var],
                'P_value': model.pvalues[var],
                'R_squared': model.rsquared,
                'N_obs': model.nobs,
                'N_clusters': df['iso3'].nunique()
            })
    
    results_df = pd.DataFrame(results)
    return results_df


def get_coef_markdown(model, var_name, decimals=3):
    """Get formatted coefficient for markdown table."""
    if var_name in model.params.index:
        coef = model.params[var_name]
        se = model.bse[var_name]
        pval = model.pvalues[var_name]
        return format_coefficient_markdown(coef, se, pval, decimals=decimals)
    else:
        return "—"


def generate_main_results_table(models: dict, df: pd.DataFrame) -> str:
    """
    Generate main results table in markdown format.
    """
    m1 = models['M1_Naive']
    m2 = models['M2_Wealth']
    m3 = models['M3_LatentDriver']
    m4 = models['M4_DoubleLock']
    m5 = models['M5_Interaction']
    
    table_lines = []
    table_lines.append("# Table 1: Main Results (Country-Clustered Standard Errors)")
    table_lines.append("")
    table_lines.append("**Final analysis using Wittgenstein Centre (WIC) high-quality data.**")
    table_lines.append("")
    table_lines.append("| Variable | Model 1<br>(Naive) | Model 2<br>(Wealth) | Model 3<br>(Latent Driver) | Model 4<br>(Double Lock) | Model 5<br>(Cushion/Interaction) |")
    table_lines.append("|----------|-------------------|-------------------|------------------------|----------------------|------------------------------|")
    
    # Intercept
    table_lines.append(f"| Intercept | {get_coef_markdown(m1, 'Intercept')} | {get_coef_markdown(m2, 'Intercept')} | {get_coef_markdown(m3, 'Intercept')} | {get_coef_markdown(m4, 'Intercept')} | {get_coef_markdown(m5, 'Intercept')} |")
    
    # Liberal Democracy
    table_lines.append(f"| Liberal Democracy | {get_coef_markdown(m1, 'v2x_libdem')} | {get_coef_markdown(m2, 'v2x_libdem')} | {get_coef_markdown(m3, 'v2x_libdem')} | {get_coef_markdown(m4, 'v2x_libdem')} | {get_coef_markdown(m5, 'v2x_libdem')} |")
    
    # Log GDP
    table_lines.append(f"| Log GDP | — | {get_coef_markdown(m2, 'log_gdp')} | {get_coef_markdown(m3, 'log_gdp')} | — | — |")
    
    # Female Tertiary Education (Model 3)
    table_lines.append(f"| Female Tertiary Education | — | — | {get_coef_markdown(m3, 'fem_edu_final')} | — | — |")
    
    # Modernity Index (Models 4 and 5)
    table_lines.append(f"| Modernity Index | — | — | — | {get_coef_markdown(m4, 'modernity_index')} | {get_coef_markdown(m5, 'modernity_index')} |")
    
    # Interaction term (Model 5)
    interaction_var_m5 = 'modernity_index:v2x_libdem' if 'modernity_index:v2x_libdem' in m5.params.index else 'v2x_libdem:modernity_index'
    table_lines.append(f"| Democracy × Modernity | — | — | — | — | {get_coef_markdown(m5, interaction_var_m5)} |")
    
    # Urbanization (Model 3)
    table_lines.append(f"| Urbanization | — | — | {get_coef_markdown(m3, 'urbanization')} | — | — |")
    
    # Female Labor Force (Models 3 and 4)
    if 'female_labor_force' in m3.params.index:
        table_lines.append(f"| Female Labor Force | — | — | {get_coef_markdown(m3, 'female_labor_force')} | {get_coef_markdown(m4, 'female_labor_force')} | — |")
    
    # Year Fixed Effects
    has_year_fe_3 = 'C(year)' in str(m3.model.formula)
    has_year_fe_4 = 'C(year)' in str(m4.model.formula)
    has_year_fe_5 = 'C(year)' in str(m5.model.formula)
    
    year_fe_3 = "Yes" if has_year_fe_3 else "—"
    year_fe_4 = "Yes" if has_year_fe_4 else "—"
    year_fe_5 = "Yes" if has_year_fe_5 else "—"
    
    table_lines.append(f"| Year Fixed Effects | — | — | {year_fe_3} | {year_fe_4} | {year_fe_5} |")
    
    # R-squared
    table_lines.append(f"| R² | {m1.rsquared:.3f} | {m2.rsquared:.3f} | {m3.rsquared:.3f} | {m4.rsquared:.3f} | {m5.rsquared:.3f} |")
    
    # Observations
    n = len(df)
    n_clusters = df['iso3'].nunique()
    table_lines.append(f"| Observations (N) | {n:,} | {n:,} | {n:,} | {n:,} | {n:,} |")
    table_lines.append(f"| Clusters (Countries) | {n_clusters} | {n_clusters} | {n_clusters} | {n_clusters} | {n_clusters} |")
    
    # Notes
    table_lines.append("")
    table_lines.append("**Note:** Standard errors clustered by country to account for within-country correlation over time.")
    table_lines.append("")
    table_lines.append("\\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001")
    table_lines.append("⚠ Marginal significance (0.01 < p < 0.05)")
    
    return "\n".join(table_lines)


def generate_democracy_cushion_table(cushion_results: dict, model_interaction, df: pd.DataFrame) -> str:
    """
    Generate Democracy Cushion effect table.
    """
    if not cushion_results:
        return ""
    
    table_lines = []
    table_lines.append("\n# Table 2: Democracy Cushion Effect")
    table_lines.append("")
    table_lines.append("**Interaction effect showing how democracy moderates the modernity-fertility relationship.**")
    table_lines.append("")
    
    # Get interaction variable name
    interaction_var = 'modernity_index:v2x_libdem' if 'modernity_index:v2x_libdem' in model_interaction.params.index else 'v2x_libdem:modernity_index'
    
    table_lines.append("| Effect | Coefficient | Std. Error | P-value |")
    table_lines.append("|--------|-------------|------------|---------|")
    table_lines.append(f"| Interaction (Democracy × Modernity) | {cushion_results['interaction_coef']:.4f} | {cushion_results['interaction_se']:.4f} | {cushion_results['interaction_pval']:.4f} |")
    table_lines.append("")
    
    # Effect at different democracy levels
    table_lines.append("## Effect of Modernity on TFR at Different Democracy Levels")
    table_lines.append("")
    table_lines.append("| Democracy Level | Effect | Interpretation |")
    table_lines.append("|----------------|--------|-----------------|")
    table_lines.append(f"| Low (0.0) | {cushion_results['effect_at_low']:.4f} | Effect in non-democratic countries |")
    table_lines.append(f"| Mean ({model_interaction.model.data.orig_exog['v2x_libdem'].mean():.3f}) | {cushion_results['effect_at_mean']:.4f} | Effect at mean democracy level |")
    table_lines.append(f"| High (1.0) | {cushion_results['effect_at_high']:.4f} | Effect in fully democratic countries |")
    table_lines.append("")
    
    # Interpretation
    if cushion_results['interaction_pval'] < 0.05:
        table_lines.append("**Interpretation:** The interaction is statistically significant, indicating that democracy moderates the negative impact of modernity on fertility. The 'Democracy Cushion' effect suggests that democratic institutions provide a buffer against fertility decline.")
    else:
        table_lines.append("**Interpretation:** The interaction is not statistically significant, suggesting limited evidence for a democracy cushion effect.")
    
    table_lines.append("")
    
    return "\n".join(table_lines)


def generate_summary_section(df: pd.DataFrame, models: dict) -> str:
    """
    Generate summary section with data description and model statistics.
    """
    lines = []
    lines.append("\n# Summary Statistics")
    lines.append("")
    lines.append("## Data Description")
    lines.append("")
    lines.append(f"- **Total observations:** {len(df):,}")
    lines.append(f"- **Unique countries:** {df['iso3'].nunique()}")
    lines.append(f"- **Year range:** {df['year'].min()} - {df['year'].max()}")
    lines.append(f"- **Data source:** Wittgenstein Centre (WIC) with interpolation for 5-year gaps")
    lines.append("")
    
    lines.append("## Model Fit Statistics")
    lines.append("")
    lines.append("| Model | R² | Observations | Clusters |")
    lines.append("|-------|----|--------------|----------|")
    for name, model in models.items():
        model_label = name.replace('_', ' ').replace('M1 Naive', 'Model 1').replace('M2 Wealth', 'Model 2').replace('M3 LatentDriver', 'Model 3').replace('M4 DoubleLock', 'Model 4').replace('M5 Interaction', 'Model 5')
        lines.append(f"| {model_label} | {model.rsquared:.4f} | {model.nobs:,} | {df['iso3'].nunique()} |")
    lines.append("")
    
    return "\n".join(lines)


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("FINAL ANALYSIS: MODERNITY AND FERTILITY")
    print("Using Wittgenstein Centre (WIC) High-Quality Data")
    print("=" * 80)
    
    # Load data
    df = load_data()
    
    # Filter to complete cases
    df = filter_data(df)
    
    # Create Modernity Index
    df = create_modernity_index(df)
    
    # Run models
    print("\n" + "=" * 80)
    print("RUNNING REGRESSION MODELS")
    print("=" * 80)
    
    # Model 1: Naive
    formula_m1 = 'tfr_final ~ v2x_libdem'
    model_m1 = run_model_clustered(formula_m1, df, "Model 1 (Naive)")
    print_model_summary(model_m1, "Model 1")
    
    # Model 2: Wealth
    formula_m2 = 'tfr_final ~ v2x_libdem + log_gdp'
    model_m2 = run_model_clustered(formula_m2, df, "Model 2 (Wealth)")
    print_model_summary(model_m2, "Model 2")
    
    # Model 3: Latent Driver
    formula_m3 = 'tfr_final ~ v2x_libdem + fem_edu_final + log_gdp + urbanization + female_labor_force + C(year)'
    model_m3 = run_model_clustered(formula_m3, df, "Model 3 (Latent Driver)")
    print_model_summary(model_m3, "Model 3")
    
    # Model 4: Double Lock
    formula_m4 = 'tfr_final ~ v2x_libdem + modernity_index + female_labor_force + C(year)'
    model_m4 = run_model_clustered(formula_m4, df, "Model 4 (Double Lock)")
    print_model_summary(model_m4, "Model 4")
    
    # Model 5: Cushion/Interaction
    formula_m5 = 'tfr_final ~ v2x_libdem * modernity_index + C(year)'
    model_m5 = run_model_clustered(formula_m5, df, "Model 5 (Cushion/Interaction)")
    print_model_summary(model_m5, "Model 5")
    
    # Calculate Democracy Cushion (using Model 5)
    cushion_results = calculate_democracy_cushion(model_m5)
    
    # Generate results table
    models_dict = {
        'M1_Naive': model_m1,
        'M2_Wealth': model_m2,
        'M3_LatentDriver': model_m3,
        'M4_DoubleLock': model_m4,
        'M5_Interaction': model_m5
    }
    
    results_table = generate_results_table(models_dict, df)
    
    # Save results
    print("\n" + "=" * 80)
    print("Saving Results")
    print("=" * 80)
    
    results_table.to_csv(OUTPUT_TABLE, index=False)
    print(f"[OK] Results table saved to {OUTPUT_TABLE}")
    
    # Generate markdown tables
    print("\nGenerating markdown tables...")
    
    main_table = generate_main_results_table(models_dict, df)
    cushion_table = generate_democracy_cushion_table(cushion_results, model_m5, df) if cushion_results else ""
    summary_section = generate_summary_section(df, models_dict)
    
    # Combine all sections
    markdown_content = []
    markdown_content.append("# Final Analysis: Modernity and Fertility")
    markdown_content.append("")
    markdown_content.append("**Using Wittgenstein Centre (WIC) High-Quality Data**")
    markdown_content.append("")
    markdown_content.append("This document presents the final regression results using high-quality data from the Wittgenstein Centre for Demography and Global Human Capital (WIC). The analysis uses interpolated data to fill 5-year gaps, maximizing sample size and statistical power.")
    markdown_content.append("")
    markdown_content.append(main_table)
    markdown_content.append(cushion_table)
    markdown_content.append(summary_section)
    
    # Save markdown file
    with open(OUTPUT_MARKDOWN, 'w', encoding='utf-8') as f:
        f.write("\n".join(markdown_content))
    print(f"[OK] Markdown results saved to {OUTPUT_MARKDOWN}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nSummary:")
    print(f"  - Total observations: {len(df):,}")
    print(f"  - Unique countries: {df['iso3'].nunique()}")
    print(f"  - Year range: {df['year'].min()} - {df['year'].max()}")
    print(f"  - CSV results saved to: {OUTPUT_TABLE}")
    print(f"  - Markdown results saved to: {OUTPUT_MARKDOWN}")
    
    if cushion_results:
        print(f"\nDemocracy Cushion Effect:")
        print(f"  Interaction coefficient: {cushion_results['interaction_coef']:.4f}")
        print(f"  P-value: {cushion_results['interaction_pval']:.4f}")
        if cushion_results['interaction_pval'] < 0.05:
            print(f"  [->] Significant: Democracy moderates the modernity-fertility relationship")
        else:
            print(f"  [->] Not significant: No evidence of democracy cushion effect")
    
    print("\n" + "=" * 80)
    print("Significance levels: * p < 0.05, ** p < 0.01, *** p < 0.001")
    print("=" * 80)


if __name__ == "__main__":
    main()
