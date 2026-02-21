"""
18f_autocorrelation_robustness.py

Generates Table S6: Autocorrelation Robustness (Annual vs 5-Year Averages).

Collapses annual panel data into non-overlapping 5-year averages and re-estimates
Model 4 (Modernity) and Model 5 (Interaction) to assess robustness to autocorrelation.

Reference: 18c_table2_clustered_se-TO-BE-USED-IN-PAPER.py for code style and data preparation.

OUTPUTS:
- results/table_S6_autocorrelation_robustness.md (Table S6 for paper)
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from typing import Tuple

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"

OUTPUT_TABLE = RESULTS_DIR / "table_S6_autocorrelation_robustness.md"

# 5-year period bins: [1990-1994, 1995-1999, 2000-2004, 2005-2009, 2010-2014, 2015-2019, 2020-2023]
PERIOD_BINS = [
    (1990, 1995, "1990-1994"),
    (1995, 2000, "1995-1999"),
    (2000, 2005, "2000-2004"),
    (2005, 2010, "2005-2009"),
    (2010, 2015, "2010-2014"),
    (2015, 2020, "2015-2019"),
    (2020, 2024, "2020-2023"),  # 2020-2023 (2024 if present)
]


def load_data() -> pd.DataFrame:
    """Load the final regression panel."""
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")

    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data with Israel dummy and interaction terms (same as 18c)."""
    print("\n" + "=" * 80)
    print("Preparing Data")
    print("=" * 80)

    df["is_israel"] = (df["iso3"] == "ISR").astype(int)
    df["israel_x_edu"] = df["is_israel"] * df["fem_edu"]

    print(f"Israel observations: {df['is_israel'].sum()}")

    return df


def filter_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to complete cases for all required variables (same as 18c).
    Applied on ANNUAL data first to ensure exact same sample.
    """
    print("\n" + "=" * 80)
    print("Filtering Data (Annual - Complete Cases)")
    print("=" * 80)

    required_vars = [
        "tfr",
        "v2x_libdem",
        "log_gdp",
        "urbanization",
        "fem_edu",
        "female_labor_force",
    ]

    print(f"Required variables: {required_vars}")
    print(f"Initial observations: {len(df):,}")

    df_filtered = df[
        required_vars + ["year", "iso3", "is_israel", "israel_x_edu"]
    ].dropna()

    print(f"Complete cases (annual): {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")

    return df_filtered


def year_to_period(year: int) -> str:
    """Map year to 5-year period bin."""
    for lo, hi, label in PERIOD_BINS:
        if lo <= year < hi:
            return label
    return "other"


def create_modernity_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Modernity Index using PCA on log_gdp, urbanization, fem_edu.
    Standardize and ensure positive correlation with log_gdp.
    """
    modernity_vars = ["log_gdp", "urbanization", "fem_edu"]
    X = df[modernity_vars].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=1)
    pc1_scores = pca.fit_transform(X_scaled).flatten()

    # Flip sign if negative correlation with log_gdp
    correlation = np.corrcoef(pc1_scores, df["log_gdp"].values)[0, 1]
    if correlation < 0:
        pc1_scores = -pc1_scores

    df = df.copy()
    df["modernity_index"] = pc1_scores
    df["israel_x_modernity"] = df["is_israel"] * df["modernity_index"]

    return df


def calculate_durbin_watson(model) -> float:
    """Calculate Durbin-Watson statistic for autocorrelation."""
    try:
        residuals = model.resid
        diff_residuals = np.diff(residuals)
        dw_stat = np.sum(diff_residuals**2) / np.sum(residuals**2)
        return float(dw_stat)
    except Exception:
        return np.nan


def collapse_to_5year(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse annual data to non-overlapping 5-year averages by iso3 and period.
    """
    print("\n" + "=" * 80)
    print("Collapsing to 5-Year Averages")
    print("=" * 80)

    df = df.copy()
    df["period"] = df["year"].apply(year_to_period)

    # Exclude any 'other' period
    df = df[df["period"] != "other"]

    continuous_vars = [
        "tfr",
        "v2x_libdem",
        "log_gdp",
        "fem_edu",
        "urbanization",
        "female_labor_force",
    ]

    # For is_israel: constant within country, take first (or max, same result)
    # For israel_x_edu: mean will give correct value (0 for non-Israel, fem_edu for Israel)
    agg_dict = {v: "mean" for v in continuous_vars}
    agg_dict["is_israel"] = "first"  # Constant within iso3
    agg_dict["israel_x_edu"] = "mean"

    df_5y = df.groupby(["iso3", "period"], as_index=False).agg(agg_dict)

    print(f"Annual N: {len(df):,} -> 5-Year N: {len(df_5y):,}")
    print(f"Unique countries: {df_5y['iso3'].nunique()}")
    print(f"Periods: {sorted(df_5y['period'].unique())}")

    return df_5y


def run_annual_diagnostics(df: pd.DataFrame) -> Tuple:
    """
    Run annual Model 4 and Model 5 with cluster-robust SEs (same as 18c/Table 2A).
    Sort by iso3, year for consistent residual ordering.
    Coefficients and residuals identical to OLS; clustering only affects p-values.
    """
    print("\n" + "=" * 80)
    print("Annual Models (Model 4 & 5) - Cluster-Robust SEs")
    print("=" * 80)

    df_sorted = df.sort_values(["iso3", "year"]).reset_index(drop=True)

    formula_m4 = "tfr ~ v2x_libdem + modernity_index + israel_x_modernity + female_labor_force + C(year)"
    formula_m5 = "tfr ~ v2x_libdem * modernity_index + C(year)"

    # Cluster-robust SEs (same as 18c) - both columns use same inference framework
    model4_annual = smf.ols(formula_m4, data=df_sorted).fit(
        cov_type="cluster",
        cov_kwds={"groups": df_sorted["iso3"]},
    )
    model5_annual = smf.ols(formula_m5, data=df_sorted).fit(
        cov_type="cluster",
        cov_kwds={"groups": df_sorted["iso3"]},
    )

    dw4 = calculate_durbin_watson(model4_annual)
    dw5 = calculate_durbin_watson(model5_annual)

    print(f"\nModel 4: Durbin-Watson = {dw4:.4f}")
    print(f"Model 5: Durbin-Watson = {dw5:.4f}")

    return model4_annual, model5_annual


def run_5year_models(df_5y: pd.DataFrame) -> Tuple:
    """
    Run Model 4 and Model 5 on 5-year data with cluster-robust SEs.
    """
    print("\n" + "=" * 80)
    print("5-Year Models (Cluster-Robust SEs)")
    print("=" * 80)

    formula_m4 = "tfr ~ v2x_libdem + modernity_index + israel_x_modernity + female_labor_force + C(period)"
    formula_m5 = "tfr ~ v2x_libdem * modernity_index + C(period)"

    model4_5y = smf.ols(formula_m4, data=df_5y).fit(
        cov_type="cluster",
        cov_kwds={"groups": df_5y["iso3"]},
    )
    model5_5y = smf.ols(formula_m5, data=df_5y).fit(
        cov_type="cluster",
        cov_kwds={"groups": df_5y["iso3"]},
    )

    dw4_5y = calculate_durbin_watson(model4_5y)
    dw5_5y = calculate_durbin_watson(model5_5y)

    print(f"\nModel 4 (5-Year): N={len(df_5y):,}, DW={dw4_5y:.4f}")
    print(f"Model 5 (5-Year): N={len(df_5y):,}, DW={dw5_5y:.4f}")

    return model4_5y, model5_5y


def format_coef_pval(coef: float, pval: float, decimals: int = 3) -> str:
    """Format coefficient with significance stars."""
    if pval < 0.001:
        stars = "***"
    elif pval < 0.01:
        stars = "**"
    elif pval < 0.05:
        stars = "*"
    else:
        stars = ""
    return f"{coef:.{decimals}f}{stars}"


def get_param(model, name: str, default=np.nan):
    """Safely get param, pvalue from model."""
    if name in model.params.index:
        return model.params[name], model.pvalues[name]
    return default, np.nan


def get_param_se(model, name: str):
    """Safely get param, se, pvalue from model."""
    if name in model.params.index:
        return model.params[name], model.bse[name], model.pvalues[name]
    return np.nan, np.nan, np.nan


def format_coef_se(coef: float, se: float, pval: float, decimals: int = 3) -> str:
    """Format coefficient with significance stars and SE in parentheses (Table 2A style)."""
    if np.isnan(coef) or np.isnan(se):
        return "-"
    if pval < 0.001:
        stars = "***"
    elif pval < 0.01:
        stars = "**"
    elif pval < 0.05:
        stars = "*"
    else:
        stars = ""
    return f"{coef:.{decimals}f}{stars}<br>({se:.{decimals}f})"


def generate_table_s6(
    model4_ann, model5_ann, model4_5y, model5_5y, n_annual: int, n_5y: int
) -> str:
    """Generate Table S6 in markdown format (S5 styling)."""
    lines = []
    lines.append("# Table S6: Autocorrelation Robustness (Annual vs 5-Year Averages)")
    lines.append("")
    lines.append("| **Variable** | **Model** | **Annual Coef (SE)** | **Annual p** | **Annual DW** | **5-Year Coef (SE)** | **5-Year p** | **5-Year DW** |")
    lines.append("|--------------|----------|----------------------|--------------|---------------|----------------------|--------------|---------------|")

    # Section header row (8 columns)
    section_row = "| {0} | | | | | | | |"

    dw4_ann = calculate_durbin_watson(model4_ann)
    dw5_ann = calculate_durbin_watson(model5_ann)
    dw4_5y = calculate_durbin_watson(model4_5y)
    dw5_5y = calculate_durbin_watson(model5_5y)

    def row(var_key: str, var_label: str, model_num: int, m_ann, m_5y, dw_ann, dw_5y):
        c_a, se_a, p_a = get_param_se(m_ann, var_key)
        c_5, se_5, p_5 = get_param_se(m_5y, var_key)
        c_a_str = format_coef_se(c_a, se_a, p_a) if not np.isnan(c_a) else "-"
        c_5_str = format_coef_se(c_5, se_5, p_5) if not np.isnan(c_5) else "-"
        p_a_str = f"{p_a:.4f}" if not np.isnan(p_a) else "-"
        p_5_str = f"{p_5:.4f}" if not np.isnan(p_5) else "-"
        return f"| {var_label} | {model_num} | {c_a_str} | {p_a_str} | {dw_ann:.3f} | {c_5_str} | {p_5_str} | {dw_5y:.3f} |"

    # Model 4 section
    lines.append(section_row.format("**Model 4**"))
    for var_key, var_label in [
        ("v2x_libdem", "Liberal Democracy"),
        ("modernity_index", "Modernity Index"),
        ("israel_x_modernity", "Israel x Modernity"),
        ("female_labor_force", "Female Labor Force"),
    ]:
        lines.append(row(var_key, var_label, 4, model4_ann, model4_5y, dw4_ann, dw4_5y))

    # Model 5 section
    lines.append(section_row.format("**Model 5**"))
    for var_key, var_label in [
        ("v2x_libdem", "Liberal Democracy"),
        ("modernity_index", "Modernity Index"),
        ("v2x_libdem:modernity_index", "Democracy x Modernity"),
    ]:
        lines.append(row(var_key, var_label, 5, model5_ann, model5_5y, dw5_ann, dw5_5y))

    lines.append("")
    lines.append("*Annual data: N = {:,} observations. 5-year data: N = {:,} country-period observations. Data collapsed to non-overlapping 5-year averages (1990-1994, 1995-1999, ..., 2020-2023). Standard errors clustered by country in both specifications. Durbin-Watson (DW) reported for residual autocorrelation.*".format(n_annual, n_5y))
    lines.append("")
    lines.append("* p < 0.05, ** p < 0.01, *** p < 0.001")

    return "\n".join(lines)


def main():
    """Main execution."""
    print("\n" + "=" * 80)
    print("TABLE S6: AUTOCORRELATION ROBUSTNESS (5-Year Averages)")
    print("=" * 80)
    print("\nGenerating Table S6 for paper.\n")

    # 1. Load & prep (same as 18c)
    df = load_data()
    df = prepare_data(df)
    df = filter_data(df)

    # 2. Create Modernity Index on annual data
    df = create_modernity_index(df)

    # 3. Run annual Model 4 & 5
    model4_annual, model5_annual = run_annual_diagnostics(df)
    n_annual = len(df)

    # 4. Collapse to 5-year averages
    df_5y = collapse_to_5year(df)

    # 5. Re-calculate Modernity Index on 5-year data
    df_5y = create_modernity_index(df_5y)

    # 6. Re-estimate Model 4 & 5 on 5-year data (cluster-robust SEs)
    model4_5y, model5_5y = run_5year_models(df_5y)
    n_5y = len(df_5y)

    # 7. Generate and save Table S6
    table = generate_table_s6(
        model4_annual, model5_annual, model4_5y, model5_5y, n_annual, n_5y
    )

    with open(OUTPUT_TABLE, "w", encoding="utf-8") as f:
        f.write(table)
    print(f"\n[OK] Table S6 saved to {OUTPUT_TABLE}")


if __name__ == "__main__":
    main()
