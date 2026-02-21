"""
11a_simpson_paradox_clustered_se.py

Simpson's Paradox Verification with Clustered Standard Errors
(Consistent with main paper methodology - Table 3)

Compares:
- Pooled OLS with Year FE (Structural/Cross-Sectional)
- Two-Way FE with Country + Year (Temporal/Within-Country)

This verifies the core Simpson's Paradox finding that education's coefficient
reverses sign between structural and temporal specifications.

IMPORTANT: Uses country-clustered robust standard errors (not HC1), consistent
with Table 2 methodology for panel data.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pathlib import Path
from typing import Dict, Tuple

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"

OUTPUT_FILE = RESULTS_DIR / "simpson_paradox_clustered_se.txt"
OUTPUT_TABLE = RESULTS_DIR / "table3_simpson_paradox_clustered.md"


def load_and_prepare_data() -> pd.DataFrame:
    """Load data and create Israel dummy/interaction."""
    print("=" * 80)
    print("Loading and Preparing Data")
    print("=" * 80)

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")

    # Create binary dummy variable for Israel
    df['is_israel'] = (df['iso3'] == 'ISR').astype(int)

    # Create interaction term
    df['israel_x_edu'] = df['is_israel'] * df['fem_edu']

    print(f"Israel observations: {df['is_israel'].sum()}")
    print(f"Countries in dataset: {df['iso3'].nunique()}")
    print(f"Years in dataset: {df['year'].min()}-{df['year'].max()}")

    return df


def prepare_regression_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to complete cases for regression."""
    model_vars = [
        'tfr', 'v2x_libdem', 'fem_edu', 'israel_x_edu',
        'log_gdp', 'urbanization', 'female_labor_force',
        'year', 'iso3'
    ]

    df_model = df[model_vars].dropna()
    print(f"\nComplete cases: {len(df_model):,} rows")
    print(f"Countries: {df_model['iso3'].nunique()}")
    print(f"Years: {df_model['year'].min()}-{df_model['year'].max()}")

    return df_model


def run_pooled_ols_clustered(df_model: pd.DataFrame) -> Tuple[object, Dict]:
    """
    Model A: Pooled OLS with Year Fixed Effects (Structural/Cross-Sectional)
    Uses country-clustered robust standard errors.
    """
    print("\n" + "=" * 80)
    print("Model A: Pooled OLS with Year FE (Structural/Cross-Sectional)")
    print("=" * 80)
    print("Standard errors clustered by country (iso3)")

    formula = 'tfr ~ v2x_libdem + fem_edu + israel_x_edu + log_gdp + urbanization + female_labor_force + C(year)'

    model = smf.ols(formula, data=df_model).fit(
        cov_type='cluster',
        cov_kwds={'groups': df_model['iso3']}
    )

    dem_coef = model.params.get('v2x_libdem')
    dem_se = model.bse.get('v2x_libdem')
    dem_pval = model.pvalues.get('v2x_libdem')
    dem_ci = model.conf_int().loc['v2x_libdem']

    edu_coef = model.params.get('fem_edu')
    edu_se = model.bse.get('fem_edu')
    edu_pval = model.pvalues.get('fem_edu')
    edu_ci = model.conf_int().loc['fem_edu']

    print(f"\nR²: {model.rsquared:.4f}")
    print(f"Observations: {len(df_model):,}")
    print(f"Clusters (Countries): {df_model['iso3'].nunique()}")

    print(f"\nDemocracy (v2x_libdem):")
    print(f"  Coefficient: {dem_coef:>10.4f}")
    print(f"  Std. Error: {dem_se:>10.4f}")
    print(f"  95% CI: [{dem_ci[0]:.4f}, {dem_ci[1]:.4f}]")
    print(f"  P-value: {dem_pval:>10.6f} {'***' if dem_pval < 0.001 else '**' if dem_pval < 0.01 else '*' if dem_pval < 0.05 else 'n.s.'}")

    print(f"\nEducation (fem_edu):")
    print(f"  Coefficient: {edu_coef:>10.6f}")
    print(f"  Std. Error: {edu_se:>10.6f}")
    print(f"  95% CI: [{edu_ci[0]:.6f}, {edu_ci[1]:.6f}]")
    print(f"  P-value: {edu_pval:>10.6f} {'***' if edu_pval < 0.001 else '**' if edu_pval < 0.01 else '*' if edu_pval < 0.05 else 'n.s.'}")

    results = {
        'model_type': 'Pooled OLS',
        'fe_type': 'Year FE only',
        'specification': 'Structural (Cross-Sectional)',
        'democracy_coef': dem_coef,
        'democracy_se': dem_se,
        'democracy_pval': dem_pval,
        'democracy_ci': dem_ci,
        'education_coef': edu_coef,
        'education_se': edu_se,
        'education_pval': edu_pval,
        'education_ci': edu_ci,
        'r_squared': model.rsquared,
        'n_obs': len(df_model),
        'n_clusters': df_model['iso3'].nunique(),
        'model': model
    }

    return model, results


def run_two_way_fe_clustered(df_model: pd.DataFrame) -> Tuple[object, Dict]:
    """
    Model C: Two-Way Fixed Effects (Country + Year)
    Uses country-clustered robust standard errors.
    """
    print("\n" + "=" * 80)
    print("Model C: Two-Way Fixed Effects (Country + Year)")
    print("=" * 80)
    print("Standard errors clustered by country (iso3)")

    formula = 'tfr ~ v2x_libdem + fem_edu + israel_x_edu + log_gdp + urbanization + female_labor_force + C(iso3) + C(year)'

    model = smf.ols(formula, data=df_model).fit(
        cov_type='cluster',
        cov_kwds={'groups': df_model['iso3']}
    )

    dem_coef = model.params.get('v2x_libdem')
    dem_se = model.bse.get('v2x_libdem')
    dem_pval = model.pvalues.get('v2x_libdem')
    dem_ci = model.conf_int().loc['v2x_libdem']

    edu_coef = model.params.get('fem_edu')
    edu_se = model.bse.get('fem_edu')
    edu_pval = model.pvalues.get('fem_edu')
    edu_ci = model.conf_int().loc['fem_edu']

    print(f"\nR²: {model.rsquared:.4f}")
    print(f"Observations: {len(df_model):,}")
    print(f"Clusters (Countries): {df_model['iso3'].nunique()}")

    print(f"\nDemocracy (v2x_libdem):")
    print(f"  Coefficient: {dem_coef:>10.4f}")
    print(f"  Std. Error: {dem_se:>10.4f}")
    print(f"  95% CI: [{dem_ci[0]:.4f}, {dem_ci[1]:.4f}]")
    print(f"  P-value: {dem_pval:>10.6f} {'***' if dem_pval < 0.001 else '**' if dem_pval < 0.01 else '*' if dem_pval < 0.05 else 'n.s.'}")

    print(f"\nEducation (fem_edu):")
    print(f"  Coefficient: {edu_coef:>10.6f}")
    print(f"  Std. Error: {edu_se:>10.6f}")
    print(f"  95% CI: [{edu_ci[0]:.6f}, {edu_ci[1]:.6f}]")
    print(f"  P-value: {edu_pval:>10.6f} {'***' if edu_pval < 0.001 else '**' if edu_pval < 0.01 else '*' if edu_pval < 0.05 else 'n.s.'}")

    results = {
        'model_type': 'Two-Way FE',
        'fe_type': 'Country + Year FE',
        'specification': 'Temporal (Within-Country)',
        'democracy_coef': dem_coef,
        'democracy_se': dem_se,
        'democracy_pval': dem_pval,
        'democracy_ci': dem_ci,
        'education_coef': edu_coef,
        'education_se': edu_se,
        'education_pval': edu_pval,
        'education_ci': edu_ci,
        'r_squared': model.rsquared,
        'n_obs': len(df_model),
        'n_clusters': df_model['iso3'].nunique(),
        'model': model
    }

    return model, results


def print_simpson_paradox_table(pooled_results: Dict, twoway_results: Dict):
    """Print Table 3 comparing structural vs. temporal specifications."""
    print("\n" + "=" * 80)
    print("TABLE 3: SIMPSON'S PARADOX - STRUCTURAL VS. TEMPORAL")
    print("=" * 80)

    print("\nInterpretation of Sign Reversal:")
    print("-" * 80)
    dem_sign_pooled = "Negative" if pooled_results['democracy_coef'] < 0 else "Positive"
    dem_sign_twoway = "Negative" if twoway_results['democracy_coef'] < 0 else "Positive"
    edu_sign_pooled = "Negative" if pooled_results['education_coef'] < 0 else "Positive"
    edu_sign_twoway = "Negative" if twoway_results['education_coef'] < 0 else "Positive"

    print(f"\nDemocracy coefficient:")
    print(f"  Pooled OLS (Structural): {dem_sign_pooled} coef = {pooled_results['democracy_coef']:.4f} (p = {pooled_results['democracy_pval']:.3f})")
    print(f"  Two-Way FE (Temporal):   {dem_sign_twoway} coef = {twoway_results['democracy_coef']:.4f} (p = {twoway_results['democracy_pval']:.3f})")

    print(f"\nEducation coefficient:")
    print(f"  Pooled OLS (Structural): {edu_sign_pooled} coef = {pooled_results['education_coef']:.6f} (p = {pooled_results['education_pval']:.6f})")
    print(f"  Two-Way FE (Temporal):   {edu_sign_twoway} coef = {twoway_results['education_coef']:.6f} (p = {twoway_results['education_pval']:.6f})")

    print("\n" + "-" * 80)
    print("SIMPSON'S PARADOX DETECTION:")
    print("-" * 80)

    # Check for sign reversal (Simpson's Paradox)
    edu_sign_reversal = (pooled_results['education_coef'] < 0) != (twoway_results['education_coef'] < 0)

    if edu_sign_reversal:
        print(f"\n[YES] SIMPSON'S PARADOX CONFIRMED for Education")
        print(f"  Between countries (structural): Education coef = {pooled_results['education_coef']:.6f} (negative)")
        print(f"  Within countries (temporal):    Education coef = {twoway_results['education_coef']:.6f} (positive)")
        print(f"\n  Interpretation: High-education societies have fewer children (structural),")
        print(f"  but within a country, rising education does not reduce fertility.")
    else:
        print(f"\n[NO] No sign reversal for Education")
        print(f"  Pooled: {pooled_results['education_coef']:.6f}, Two-Way FE: {twoway_results['education_coef']:.6f}")


def generate_markdown_table(pooled_results: Dict, twoway_results: Dict):
    """Generate markdown Table 3 for paper."""

    def sig_stars(pval):
        if pval < 0.001:
            return "***"
        elif pval < 0.01:
            return "**"
        elif pval < 0.05:
            return "*"
        else:
            return ""

    def format_coef_se(coef, se, pval, decimals=4):
        """Format coefficient with significance stars and SE in parentheses (Table 2A style)."""
        sig = sig_stars(pval)
        return f"{coef:.{decimals}f}{sig}<br>({se:.{decimals}f})"

    table_md = """# Table 3: Simpson's Paradox - Structural vs. Temporal Effects

## Clustered Standard Errors (Country-Clustered, N = clusters)

| **Specification** | **Model Type** | **Democracy (SE)** | **Education (SE)** | **R squared** | **N (Clusters)** |
|-------------------|----------------|--------------------|--------------------|--------|------------------|
| **Structural** (Cross-Country) | Pooled OLS + Year FE | {dem_pooled} | {edu_pooled} | {r2_pooled:.3f} | {n_pooled:,} ({c_pooled}) |
| **Temporal** (Within-Country) | Two-Way FE (Country + Year) | {dem_twoway} | {edu_twoway} | {r2_twoway:.3f} | {n_twoway:,} ({c_twoway}) |

**Notes:**
- Standard errors clustered by country to account for within-country serial correlation over time
- ***p < 0.001, **p < 0.01, *p < 0.05
- Structural specification: Compares across different countries in each year (does high-edu countries have lower TFR?)
- Temporal specification: Tracks changes within each country over time (does rising education within a country reduce TFR?)
- Simpson's Paradox: Education coefficient reverses sign between specifications
  - Structural (between countries): Negative coefficient indicates high-education societies have lower TFR
  - Temporal (within countries): Positive coefficient indicates rising education within a country does NOT reduce TFR
- Formula: tfr ~ v2x_libdem + fem_edu + israel_x_edu + log_gdp + urbanization + female_labor_force + [FE]
"""

    table_md = table_md.format(
        dem_pooled=format_coef_se(pooled_results['democracy_coef'], pooled_results['democracy_se'], pooled_results['democracy_pval'], decimals=4),
        edu_pooled=format_coef_se(pooled_results['education_coef'], pooled_results['education_se'], pooled_results['education_pval'], decimals=4),
        r2_pooled=pooled_results['r_squared'],
        n_pooled=pooled_results['n_obs'],
        c_pooled=pooled_results['n_clusters'],
        dem_twoway=format_coef_se(twoway_results['democracy_coef'], twoway_results['democracy_se'], twoway_results['democracy_pval'], decimals=4),
        edu_twoway=format_coef_se(twoway_results['education_coef'], twoway_results['education_se'], twoway_results['education_pval'], decimals=4),
        r2_twoway=twoway_results['r_squared'],
        n_twoway=twoway_results['n_obs'],
        c_twoway=twoway_results['n_clusters']
    )

    return table_md


def main():
    """Main execution."""
    # Load and prepare data
    df = load_and_prepare_data()
    df_model = prepare_regression_data(df)

    # Run models with clustered SEs
    model_pooled, results_pooled = run_pooled_ols_clustered(df_model)
    model_twoway, results_twoway = run_two_way_fe_clustered(df_model)

    # Print Simpson's Paradox analysis
    print_simpson_paradox_table(results_pooled, results_twoway)

    # Generate markdown table
    table_md = generate_markdown_table(results_pooled, results_twoway)

    # Write to files
    print("\n" + "=" * 80)
    print("Writing outputs...")
    print("=" * 80)

    with open(OUTPUT_TABLE, 'w', encoding='utf-8') as f:
        f.write(table_md)
    print(f"\n[WRITTEN] Markdown table to: {OUTPUT_TABLE}")

    # Write text summary
    with open(OUTPUT_FILE, 'w') as f:
        f.write("SIMPSON'S PARADOX VERIFICATION WITH CLUSTERED STANDARD ERRORS\n")
        f.write("=" * 80 + "\n\n")

        f.write("POOLED OLS (Structural/Cross-Sectional):\n")
        f.write("-" * 80 + "\n")
        f.write(f"Democracy: {results_pooled['democracy_coef']:.6f} (SE={results_pooled['democracy_se']:.6f}, p={results_pooled['democracy_pval']:.6f})\n")
        f.write(f"Education: {results_pooled['education_coef']:.6f} (SE={results_pooled['education_se']:.6f}, p={results_pooled['education_pval']:.6f})\n")
        f.write(f"R²: {results_pooled['r_squared']:.4f}\n")
        f.write(f"N: {results_pooled['n_obs']:,} observations, {results_pooled['n_clusters']} clusters\n\n")

        f.write("TWO-WAY FE (Temporal/Within-Country):\n")
        f.write("-" * 80 + "\n")
        f.write(f"Democracy: {results_twoway['democracy_coef']:.6f} (SE={results_twoway['democracy_se']:.6f}, p={results_twoway['democracy_pval']:.6f})\n")
        f.write(f"Education: {results_twoway['education_coef']:.6f} (SE={results_twoway['education_se']:.6f}, p={results_twoway['education_pval']:.6f})\n")
        f.write(f"R²: {results_twoway['r_squared']:.4f}\n")
        f.write(f"N: {results_twoway['n_obs']:,} observations, {results_twoway['n_clusters']} clusters\n\n")

        f.write("SIMPSON'S PARADOX:\n")
        f.write("-" * 80 + "\n")
        edu_reversal = (results_pooled['education_coef'] < 0) != (results_twoway['education_coef'] < 0)
        f.write(f"Education sign reversal: {'YES' if edu_reversal else 'NO'}\n")

    print(f"[WRITTEN] Text summary to: {OUTPUT_FILE}\n")

    print("=" * 80)
    print("VERIFICATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
