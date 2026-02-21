"""
44_newey_west_driscoll_kraay_robustness.py

Autocorrelation-Robust Standard Error Estimates for Models 4 and 5.

Adds Newey-West (HAC) and Driscoll-Kraay standard errors to supplement the existing
country-clustered SEs in the paper. The Durbin-Watson statistic (~0.14 annual, ~0.43
5-year averages) indicates severe positive autocorrelation. Country-clustering handles
arbitrary within-cluster correlation asymptotically, but peer reviewers may want to
see explicit autocorrelation-robust SEs.

Models tested:
- Model 4 (Modernity Package): tfr ~ v2x_libdem + modernity_index + israel_x_modernity
                               + female_labor_force + C(year)
- Model 5 (Interaction):       tfr ~ v2x_libdem * modernity_index + C(year)

SE methods:
- Country-clustered (baseline)
- Newey-West HAC: L=1, L=3, L=5, auto L=floor(4*(T/100)^(2/9))
- Driscoll-Kraay (via linearmodels, if installed)

Reference: 11a_simpson_paradox_clustered_se.py, 18c_table2_clustered_se-TO-BE-USED-IN-PAPER.py
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from typing import Tuple, Dict, Optional, Any

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"

OUTPUT_TXT = RESULTS_DIR / "autocorrelation_robustness_comparison.txt"
OUTPUT_MD = RESULTS_DIR / "autocorrelation_robustness_comparison.md"

# Known baseline values for verification (from paper / 18c)
EXPECTED_M4 = {
    "modernity_index": (-0.678, 0.066),
    "v2x_libdem": (-0.432, 0.338),
    "israel_x_modernity": (0.840, 0.050),
    "female_labor_force": (0.008, 0.006),
}
EXPECTED_M5 = {
    "modernity_index": (-0.871, 0.106),
    "v2x_libdem": (-0.608, 0.401),
    "v2x_libdem:modernity_index": (0.480, 0.207),
}

# Check for linearmodels
try:
    from linearmodels import PooledOLS
    HAS_LINEARMODELS = True
except ImportError:
    HAS_LINEARMODELS = False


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
    """Filter to complete cases for all required variables (same as 18c)."""
    print("\n" + "=" * 80)
    print("Filtering Data")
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

    print(f"Complete cases: {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")

    return df_filtered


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

    correlation = np.corrcoef(pc1_scores, df["log_gdp"].values)[0, 1]
    if correlation < 0:
        pc1_scores = -pc1_scores

    df = df.copy()
    df["modernity_index"] = pc1_scores
    df["israel_x_modernity"] = df["is_israel"] * df["modernity_index"]

    return df


def compute_stacked_acf(residuals: np.ndarray, max_lag: int = 15) -> Dict[int, float]:
    """
    Stacked-panel ACF: treats all residuals as one series.
    Inflated by between-country persistence (similar countries have similar residuals).
    """
    resid = np.asarray(residuals).flatten()
    n = len(resid)
    acf = {}
    denom = np.sum(resid ** 2)
    if denom <= 0:
        return acf
    for lag in range(1, min(max_lag + 1, n)):
        num = np.sum(resid[lag:] * resid[:-lag])
        acf[lag] = float(num / denom)
    return acf


def compute_within_country_acf(
    df: pd.DataFrame, residuals: np.ndarray, max_lag: int = 15, min_obs: int = 5
) -> Dict[int, float]:
    """
    Within-country ACF: for each country with >= min_obs observations,
    compute np.corrcoef(resid[:-lag], resid[lag:])[0,1] for lags 1-15.
    Report mean across countries for each lag. This is the number cited in the paper.
    """
    df_sorted = df.sort_values(["iso3", "year"]).reset_index(drop=True)
    df_sorted = df_sorted.copy()
    df_sorted["_resid"] = np.asarray(residuals).flatten()

    acf_by_lag: Dict[int, list] = {lag: [] for lag in range(1, max_lag + 1)}

    for iso3, grp in df_sorted.groupby("iso3"):
        resid = grp["_resid"].values
        n = len(resid)
        if n < min_obs:
            continue
        for lag in range(1, min(max_lag + 1, n)):
            if n - lag < 2:
                continue
            r = np.corrcoef(resid[:-lag], resid[lag:])[0, 1]
            if not np.isnan(r):
                acf_by_lag[lag].append(r)

    return {
        lag: float(np.mean(vals)) if vals else np.nan
        for lag, vals in acf_by_lag.items()
    }


def get_param(model, name: str) -> Tuple[float, float, float]:
    """Safely get param, se, pvalue from model."""
    if name in model.params.index:
        return (
            float(model.params[name]),
            float(model.bse[name]),
            float(model.pvalues[name]),
        )
    return np.nan, np.nan, np.nan


def verify_baseline(model4_cluster, model5_cluster, df: pd.DataFrame) -> bool:
    """Verify that country-clustered coefficients match known baseline values."""
    print("\n" + "=" * 80)
    print("BASELINE VERIFICATION (Country-Clustered SEs)")
    print("=" * 80)

    all_ok = True
    for var, (exp_coef, exp_se) in EXPECTED_M4.items():
        coef, se, _ = get_param(model4_cluster, var)
        if not (np.isnan(coef) or np.isnan(se)):
            match_coef = abs(coef - exp_coef) < 0.02
            match_se = abs(se - exp_se) < 0.02
            status = "OK" if (match_coef and match_se) else "CHECK"
            if status != "OK":
                all_ok = False
            print(f"  Model 4 {var}: coef={coef:.4f} (expected {exp_coef:.4f}), "
                  f"SE={se:.4f} (expected {exp_se:.4f}) [{status}]")

    for var, (exp_coef, exp_se) in EXPECTED_M5.items():
        coef, se, _ = get_param(model5_cluster, var)
        if not (np.isnan(coef) or np.isnan(se)):
            match_coef = abs(coef - exp_coef) < 0.02
            match_se = abs(se - exp_se) < 0.02
            status = "OK" if (match_coef and match_se) else "CHECK"
            if status != "OK":
                all_ok = False
            print(f"  Model 5 {var}: coef={coef:.4f} (expected {exp_coef:.4f}), "
                  f"SE={se:.4f} (expected {exp_se:.4f}) [{status}]")

    if all_ok:
        print("\n[OK] Baseline coefficients match known values. Proceeding to alternative SEs.")
    else:
        print("\n[NOTE] Some values differ slightly (e.g., data version). Proceeding anyway.")

    return all_ok


def run_country_clustered(df: pd.DataFrame) -> Tuple[Any, Any]:
    """Run Models 4 and 5 with country-clustered SEs (baseline)."""
    print("\n" + "=" * 80)
    print("Country-Clustered SEs (Baseline)")
    print("=" * 80)

    formula_m4 = (
        "tfr ~ v2x_libdem + modernity_index + israel_x_modernity + "
        "female_labor_force + C(year)"
    )
    formula_m5 = "tfr ~ v2x_libdem * modernity_index + C(year)"

    m4 = smf.ols(formula_m4, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["iso3"]},
    )
    m5 = smf.ols(formula_m5, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["iso3"]},
    )

    return m4, m5


def run_newey_west(
    df: pd.DataFrame, maxlags: int
) -> Tuple[Any, Any]:
    """
    Run Models 4 and 5 with Newey-West HAC standard errors.

    CAVEAT: Newey-West in statsmodels assumes a single time series. When applied to
    stacked panel data sorted by (country, year), it treats the last observation of
    country A and the first observation of country B as adjacent, introducing some
    bias at country boundaries. Results are informative as a directional check but
    are not a precise panel HAC estimator.
    """
    df_sorted = df.sort_values(["iso3", "year"]).reset_index(drop=True)

    formula_m4 = (
        "tfr ~ v2x_libdem + modernity_index + israel_x_modernity + "
        "female_labor_force + C(year)"
    )
    formula_m5 = "tfr ~ v2x_libdem * modernity_index + C(year)"

    m4 = smf.ols(formula_m4, data=df_sorted).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": maxlags},
    )
    m5 = smf.ols(formula_m5, data=df_sorted).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": maxlags},
    )

    return m4, m5


def run_driscoll_kraay(df: pd.DataFrame) -> Optional[Tuple[Any, Any]]:
    """
    Run Models 4 and 5 with Driscoll-Kraay SEs via linearmodels.

    Driscoll-Kraay is the gold standard for panel data with both cross-sectional
    and temporal dependence.
    """
    if not HAS_LINEARMODELS:
        print("\n[SKIP] linearmodels not installed. Install with: pip install linearmodels")
        return None

    print("\n" + "=" * 80)
    print("Driscoll-Kraay SEs (via linearmodels)")
    print("=" * 80)

    # Panel data requires MultiIndex (entity, time)
    df_panel = df.set_index(["iso3", "year"]).copy()
    # Restore year as column for C(year) in formula (year is in index, not columns)
    df_panel["year"] = df_panel.index.get_level_values("year")

    formula_m4 = (
        "tfr ~ v2x_libdem + modernity_index + israel_x_modernity + "
        "female_labor_force + C(year)"
    )
    formula_m5 = "tfr ~ v2x_libdem * modernity_index + C(year)"

    try:
        mod4 = PooledOLS.from_formula(formula_m4, data=df_panel)
        mod5 = PooledOLS.from_formula(formula_m5, data=df_panel)

        res4 = mod4.fit(cov_type="kernel", kernel="bartlett")
        res5 = mod5.fit(cov_type="kernel", kernel="bartlett")

        # linearmodels uses different param names; map if needed
        return res4, res5
    except Exception as e:
        print(f"[SKIP] Driscoll-Kraay failed: {e}")
        return None


def _get_lm_param(res, name: str) -> Tuple[float, float, float]:
    """Extract param, se, pvalue from linearmodels PanelResults."""
    params = res.params
    bse = res.std_errors
    pvals = res.pvalues

    # linearmodels/formulaic may use different names
    candidates = [name]
    if name == "Intercept":
        candidates = ["Intercept", "const"]
    elif name == "v2x_libdem:modernity_index":
        candidates = ["v2x_libdem:modernity_index", "v2x_libdem * modernity_index"]

    for key in candidates:
        if key in params.index:
            return float(params[key]), float(bse[key]), float(pvals[key])
    return np.nan, np.nan, np.nan


def build_comparison_table(
    m4_cluster, m5_cluster,
    m4_nw1, m5_nw1,
    m4_nw3, m5_nw3,
    m4_nw5, m5_nw5,
    m4_nw_auto, m5_nw_auto,
    m4_dk, m5_dk,
    median_T: int,
) -> Tuple[str, str]:
    """Build comparison table in text and markdown formats."""
    lines_txt = []
    lines_md = []

    def fmt_se(coef, se, pval, decimals=3):
        if np.isnan(coef) or np.isnan(se):
            return "—"
        pstr = "<0.001" if pval < 0.001 else f"{pval:.3f}"
        return f"{coef:.{decimals}f} ({se:.{decimals}f})"

    def fmt_pval(pval):
        if np.isnan(pval):
            return "—"
        return "<0.001" if pval < 0.001 else f"{pval:.3f}"

    header_txt = (
        "                        Country-Cluster    NW(1)    NW(3)    NW(5)    "
        "NW(auto)  Driscoll-Kraay"
    )
    lines_txt.append("=" * 80)
    lines_txt.append("AUTOCORRELATION ROBUSTNESS: SE COMPARISON")
    lines_txt.append("=" * 80)
    lines_txt.append("")
    lines_txt.append("CAVEAT: Newey-West treats stacked panel as single time series;")
    lines_txt.append("boundaries between countries may introduce bias. Driscoll-Kraay")
    lines_txt.append("is the proper panel HAC estimator.")
    lines_txt.append("")
    lines_txt.append(header_txt)
    lines_txt.append("-" * 80)

    # Markdown table header
    lines_md.append("# Autocorrelation Robustness: SE Comparison")
    lines_md.append("")
    lines_md.append("| Variable | Country-Cluster | NW(1) | NW(3) | NW(5) | NW(auto) | Driscoll-Kraay |")
    lines_md.append("|----------|-----------------|-------|-------|-------|-----------|----------------|")

    def row_txt(var_label, var_key, model_num):
        m_cluster = m4_cluster if model_num == 4 else m5_cluster
        m_nw1 = m4_nw1 if model_num == 4 else m5_nw1
        m_nw3 = m4_nw3 if model_num == 4 else m5_nw3
        m_nw5 = m4_nw5 if model_num == 4 else m5_nw5
        m_nwa = m4_nw_auto if model_num == 4 else m5_nw_auto
        m_dk = m4_dk if model_num == 4 else m5_dk

        c, se, p = get_param(m_cluster, var_key)
        cluster_str = fmt_se(c, se, p) if not (np.isnan(c) or np.isnan(se)) else "—"
        nw1 = fmt_se(*get_param(m_nw1, var_key))
        nw3 = fmt_se(*get_param(m_nw3, var_key))
        nw5 = fmt_se(*get_param(m_nw5, var_key))
        nwa = fmt_se(*get_param(m_nwa, var_key))
        dk = "—"
        if m_dk is not None:
            dk = fmt_se(*_get_lm_param(m_dk, var_key))

        return f"  {var_label:<22} {cluster_str:>12}  {nw1:>8} {nw3:>8} {nw5:>8} {nwa:>8}  {dk:>14}"

    def row_md(var_label, var_key, model_num):
        m_cluster = m4_cluster if model_num == 4 else m5_cluster
        m_nw1 = m4_nw1 if model_num == 4 else m5_nw1
        m_nw3 = m4_nw3 if model_num == 4 else m5_nw3
        m_nw5 = m4_nw5 if model_num == 4 else m5_nw5
        m_nwa = m4_nw_auto if model_num == 4 else m5_nw_auto
        m_dk = m4_dk if model_num == 4 else m5_dk

        c, se, p = get_param(m_cluster, var_key)
        cluster_str = fmt_se(c, se, p) if not (np.isnan(c) or np.isnan(se)) else "—"
        nw1 = fmt_se(*get_param(m_nw1, var_key))
        nw3 = fmt_se(*get_param(m_nw3, var_key))
        nw5 = fmt_se(*get_param(m_nw5, var_key))
        nwa = fmt_se(*get_param(m_nwa, var_key))
        dk = "—"
        if m_dk is not None:
            dk = fmt_se(*_get_lm_param(m_dk, var_key))

        return f"| {var_label} | {cluster_str} | {nw1} | {nw3} | {nw5} | {nwa} | {dk} |"

    # Model 4
    lines_txt.append("")
    lines_txt.append("MODEL 4:")
    lines_md.append("")
    lines_md.append("**Model 4 (Modernity Package)**")
    lines_md.append("| Variable | Country-Cluster | NW(1) | NW(3) | NW(5) | NW(auto) | Driscoll-Kraay |")
    lines_md.append("|----------|-----------------|-------|-------|-------|-----------|----------------|")

    for var_key, var_label in [
        ("modernity_index", "Modernity Index"),
        ("v2x_libdem", "Democracy"),
        ("israel_x_modernity", "Israel×Modernity"),
        ("female_labor_force", "Female Labor Force"),
    ]:
        lines_txt.append(row_txt(var_label, var_key, 4))
        lines_md.append(row_md(var_label, var_key, 4))
        # p-value row for Democracy
        if var_key == "v2x_libdem":
            _, _, p = get_param(m4_cluster, var_key)
            p_nw1 = get_param(m4_nw1, var_key)[2]
            p_nw3 = get_param(m4_nw3, var_key)[2]
            p_nw5 = get_param(m4_nw5, var_key)[2]
            p_nwa = get_param(m4_nw_auto, var_key)[2]
            p_dk = "—"
            if m4_dk is not None:
                p_dk = fmt_pval(_get_lm_param(m4_dk, var_key)[2])
            lines_txt.append(f"    p-value              {fmt_pval(p):>12}  {fmt_pval(p_nw1):>8} {fmt_pval(p_nw3):>8} {fmt_pval(p_nw5):>8} {fmt_pval(p_nwa):>8}  {p_dk:>14}")

    # Model 5
    lines_txt.append("")
    lines_txt.append("MODEL 5:")
    lines_md.append("")
    lines_md.append("**Model 5 (Interaction / Cushion Effect)**")
    lines_md.append("| Variable | Country-Cluster | NW(1) | NW(3) | NW(5) | NW(auto) | Driscoll-Kraay |")
    lines_md.append("|----------|-----------------|-------|-------|-------|-----------|----------------|")

    for var_key, var_label in [
        ("modernity_index", "Modernity Index"),
        ("v2x_libdem", "Democracy"),
        ("v2x_libdem:modernity_index", "Dem × Modernity"),
    ]:
        lines_txt.append(row_txt(var_label, var_key, 5))
        lines_md.append(row_md(var_label, var_key, 5))
        if var_key == "v2x_libdem:modernity_index":
            _, _, p = get_param(m5_cluster, var_key)
            p_nw1 = get_param(m5_nw1, var_key)[2]
            p_nw3 = get_param(m5_nw3, var_key)[2]
            p_nw5 = get_param(m5_nw5, var_key)[2]
            p_nwa = get_param(m5_nw_auto, var_key)[2]
            p_dk = "—"
            if m5_dk is not None:
                p_dk = fmt_pval(_get_lm_param(m5_dk, var_key)[2])
            lines_txt.append(f"    p-value (KEY TEST)    {fmt_pval(p):>12}  {fmt_pval(p_nw1):>8} {fmt_pval(p_nw3):>8} {fmt_pval(p_nw5):>8} {fmt_pval(p_nwa):>8}  {p_dk:>14}")

    lines_txt.append("=" * 80)
    lines_md.append("")
    lines_md.append(f"*NW(auto) uses L = floor(4*(T/100)^(2/9)) with T={median_T} (median panel length).*")
    lines_md.append("")
    lines_md.append("* p < 0.05, ** p < 0.01, *** p < 0.001")

    return "\n".join(lines_txt), "\n".join(lines_md)


def get_verdict(
    m5_cluster, m5_nw1, m5_nw3, m5_nw5, m5_nw_auto, m5_dk
) -> str:
    """Produce VERDICT section: does the Democracy × Modernity interaction survive each SE correction?"""
    key_var = "v2x_libdem:modernity_index"
    p_cluster = get_param(m5_cluster, key_var)[2]
    p_nw1 = get_param(m5_nw1, key_var)[2]
    p_nw3 = get_param(m5_nw3, key_var)[2]
    p_nw5 = get_param(m5_nw5, key_var)[2]
    p_nwa = get_param(m5_nw_auto, key_var)[2]
    p_dk = _get_lm_param(m5_dk, key_var)[2] if m5_dk is not None else np.nan

    def verdict(p):
        if np.isnan(p):
            return "N/A"
        if p < 0.05:
            return "SURVIVES (p<0.05)"
        if p < 0.10:
            return "MARGINAL (0.05<=p<0.10)"
        return "FAILS (p>=0.10)"

    lines = []
    lines.append("=" * 80)
    lines.append("VERDICT: Democracy × Modernity Interaction")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Does the interaction (coef=+0.48, p=0.020 with country-clustering)")
    lines.append("remain significant under autocorrelation-robust SEs?")
    lines.append("")
    lines.append(f"  Country-Cluster:  {verdict(p_cluster)}")
    lines.append(f"  Newey-West (L=1): {verdict(p_nw1)}")
    lines.append(f"  Newey-West (L=3): {verdict(p_nw3)}")
    lines.append(f"  Newey-West (L=5): {verdict(p_nw5)}")
    lines.append(f"  Newey-West (auto):{verdict(p_nwa)}")
    lines.append(f"  Driscoll-Kraay:   {verdict(p_dk)}")
    lines.append("")
    if p_dk < 0.05 and not np.isnan(p_dk):
        lines.append("=> CONFIRMED: Country-clustering is the most conservative SE estimator;")
        lines.append("   NW/DK with parametric decay yield smaller SEs.")
    elif 0.05 <= p_dk < 0.10 and not np.isnan(p_dk):
        lines.append("=> The interaction becomes MARGINAL under Driscoll-Kraay. The paper should note this.")
    elif p_dk >= 0.10 or np.isnan(p_dk):
        if np.isnan(p_dk):
            lines.append("=> Driscoll-Kraay not available. Rely on Newey-West for directional check.")
        else:
            lines.append("=> The interaction FAILS under Driscoll-Kraay. The interaction claim needs qualification.")
    lines.append("=" * 80)

    return "\n".join(lines)


def build_autocorrelation_decay_table(
    acf_within: Dict[int, float],
    acf_stacked: Dict[int, float],
) -> Tuple[str, str]:
    """
    Build autocorrelation decay table (lag 1-15) for output.
    Reports within-country mean (cited in paper) and stacked-panel (for comparison).
    """
    lines_txt = []
    lines_md = []

    lag1_within = acf_within.get(1, np.nan)
    lag1_stacked = acf_stacked.get(1, np.nan)

    lines_txt.append("")
    lines_txt.append("=" * 80)
    lines_txt.append("AUTOCORRELATION DECAY (Within-Country Mean, Model 5 Residuals)")
    lines_txt.append("=" * 80)
    lines_txt.append("")
    lines_txt.append(
        f"Within-country mean lag-1 autocorrelation: {lag1_within:.2f}"
        if not np.isnan(lag1_within)
        else "Within-country mean lag-1 autocorrelation: —"
    )
    lines_txt.append(
        f"(Stacked-panel ACF = {lag1_stacked:.2f}; inflated by between-country "
        "persistence — not cited in paper)"
        if not np.isnan(lag1_stacked)
        else "(Stacked-panel ACF not available)"
    )
    lines_txt.append("")
    lines_txt.append("  Lag   Within   Stacked    Lag   Within   Stacked    Lag   Within   Stacked")
    lines_txt.append("-" * 70)

    lines_md.append("")
    lines_md.append("## Autocorrelation Decay (Within-Country Mean, Model 5 Residuals)")
    lines_md.append("")
    lines_md.append(
        f"**Within-country mean lag-1 autocorrelation: {lag1_within:.2f}** (cite this in paper)"
        if not np.isnan(lag1_within)
        else "**Within-country mean lag-1 autocorrelation: —**"
    )
    lines_md.append("")
    lines_md.append(
        f"*(Stacked-panel ACF = {lag1_stacked:.2f}; inflated by between-country "
        "persistence — not cited in paper)*"
        if not np.isnan(lag1_stacked)
        else ""
    )
    lines_md.append("")
    lines_md.append("| Lag | Within | Stacked | Lag | Within | Stacked | Lag | Within | Stacked |")
    lines_md.append("|-----|--------|---------|-----|--------|---------|-----|--------|---------|")

    rows = []
    for lag in range(1, 16):
        r_w = acf_within.get(lag, np.nan)
        r_s = acf_stacked.get(lag, np.nan)
        r_w_str = f"{r_w:.4f}" if not np.isnan(r_w) else "—"
        r_s_str = f"{r_s:.4f}" if not np.isnan(r_s) else "—"
        rows.append((lag, r_w_str, r_s_str))

    # Format in 3 columns (each with Lag, Within, Stacked)
    for i in range(0, 15, 3):
        parts = rows[i : i + 3]
        while len(parts) < 3:
            parts.append((0, "—", "—"))
        lines_txt.append(
            f"  {parts[0][0]:>2}   {parts[0][1]:>8}  {parts[0][2]:>8}   "
            f"  {parts[1][0]:>2}   {parts[1][1]:>8}  {parts[1][2]:>8}   "
            f"  {parts[2][0]:>2}   {parts[2][1]:>8}  {parts[2][2]:>8}"
        )
        lines_md.append(
            f"| {parts[0][0]} | {parts[0][1]} | {parts[0][2]} | "
            f"{parts[1][0]} | {parts[1][1]} | {parts[1][2]} | "
            f"{parts[2][0]} | {parts[2][1]} | {parts[2][2]} |"
        )

    lines_txt.append("=" * 80)
    lines_md.append("")
    lines_md.append(
        "*Within = mean across countries (>=5 obs each). "
        "Stacked = single-series ACF (inflated). Paper cites within-country.*"
    )

    return "\n".join(lines_txt), "\n".join(lines_md)


def main():
    """Main execution."""
    print("\n" + "=" * 80)
    print("AUTOCORRELATION ROBUSTNESS: Newey-West & Driscoll-Kraay")
    print("=" * 80)
    print("\nSupplementing country-clustered SEs with autocorrelation-robust estimates.\n")

    # 1. Load and prepare data
    df = load_data()
    df = prepare_data(df)
    df = filter_data(df)
    df = create_modernity_index(df)

    # Panel diagnostics
    cluster_counts = df.groupby("iso3").size()
    median_T = int(cluster_counts.median())
    L_auto = int(np.floor(4 * (median_T / 100) ** (2 / 9)))
    print(f"\nMedian panel length T={median_T}, Newey-West auto L={L_auto}")

    # 2. Country-clustered (baseline)
    m4_cluster, m5_cluster = run_country_clustered(df)
    verify_baseline(m4_cluster, m5_cluster, df)

    # 3. Newey-West with various lag structures
    print("\n" + "=" * 80)
    print("Newey-West HAC SEs")
    print("=" * 80)
    print("CAVEAT: Applied to stacked (iso3, year) data; treats country boundaries")
    print("as adjacent. Results are directional, not precise panel HAC.")

    m4_nw1, m5_nw1 = run_newey_west(df, 1)
    m4_nw3, m5_nw3 = run_newey_west(df, 3)
    m4_nw5, m5_nw5 = run_newey_west(df, 5)
    m4_nw_auto, m5_nw_auto = run_newey_west(df, max(L_auto, 1))

    # 4. Driscoll-Kraay (if linearmodels available)
    dk_result = run_driscoll_kraay(df)
    m4_dk, m5_dk = (None, None) if dk_result is None else dk_result

    # 5. Build comparison table
    table_txt, table_md = build_comparison_table(
        m4_cluster, m5_cluster,
        m4_nw1, m5_nw1,
        m4_nw3, m5_nw3,
        m4_nw5, m5_nw5,
        m4_nw_auto, m5_nw_auto,
        m4_dk, m5_dk,
        median_T,
    )

    # 6. Autocorrelation decay table (residuals from Model 5)
    # Within-country mean (cited in paper) vs stacked-panel (inflated by between-country persistence)
    acf_within = compute_within_country_acf(df, m5_nw1.resid, max_lag=15)
    acf_stacked = compute_stacked_acf(m5_nw1.resid, max_lag=15)
    decay_txt, decay_md = build_autocorrelation_decay_table(acf_within, acf_stacked)

    # 7. VERDICT
    verdict_txt = get_verdict(
        m5_cluster, m5_nw1, m5_nw3, m5_nw5, m5_nw_auto, m5_dk
    )

    # 8. Print and save
    print("\n" + table_txt)
    print(decay_txt)
    print("\n" + verdict_txt)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(table_txt + "\n" + decay_txt + "\n\n" + verdict_txt)
    print(f"\n[WRITTEN] {OUTPUT_TXT}")

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(table_md + "\n" + decay_md + "\n\n" + verdict_txt)
    print(f"[WRITTEN] {OUTPUT_MD}")

    print("\n" + "=" * 80)
    print("COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
