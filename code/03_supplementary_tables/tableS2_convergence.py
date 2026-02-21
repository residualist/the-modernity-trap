"""
22b_convergence_test.py

Convergence and Stationarity Tests for Wealthy Democracies
Tests whether TFR in wealthy democracies is converging to a structural equilibrium
or simply trending downward (non-stationary).

Two tests:
1. Sigma-Convergence: Tests if variance of TFR is decreasing over time
2. Unit Root Test (ADF): Tests if mean TFR is stationary or has a unit root
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.tsa.stattools import adfuller
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"
OUTPUT_FILE = RESULTS_DIR / "convergence_test_results.txt"

# Modern Regime thresholds (matches Script 22a exactly)
DEMOCRACY_THRESHOLD = 0.7  # v2x_libdem >= 0.7
GDP_THRESHOLD = 10.0  # log_gdp >= 10.0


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


def filter_to_standard_sample(df):
    """
    Filter to standard sample (matches Script 18/22a).
    Drop missing: tfr, v2x_libdem, log_gdp, female_labor_force
    """
    print("\n" + "=" * 80)
    print("Filtering to Standard Sample")
    print("=" * 80)
    
    # Required variables - matches Script 18/22a filtering
    required_vars = [
        'tfr', 'v2x_libdem', 'log_gdp', 'female_labor_force'
    ]
    
    print(f"\nRequired variables: {required_vars}")
    print(f"Initial observations: {len(df):,}")
    
    df_filtered = df[required_vars + ['year', 'iso3']].dropna(subset=required_vars)
    
    print(f"Complete cases: {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")
    
    return df_filtered


def filter_modern_regime(df):
    """
    Filter to "Modern Regime" cluster (matches Script 22a exactly):
    - v2x_libdem >= 0.7 (Democracy threshold)
    - log_gdp >= 10.0 (Wealth threshold)
    - Exclude Israel: iso3 != 'ISR'
    """
    print("\n" + "=" * 80)
    print("Filtering to Modern Regime Cluster")
    print("=" * 80)
    print("(Matches Script 22a: v2x_libdem >= 0.7, log_gdp >= 10.0, exclude ISR)")
    
    initial_n = len(df)
    
    # Democracy filter
    df_filtered = df[df['v2x_libdem'] >= DEMOCRACY_THRESHOLD].copy()
    print(f"\nAfter democracy filter (v2x_libdem >= {DEMOCRACY_THRESHOLD}): {len(df_filtered):,} rows")
    
    # Wealth filter
    df_filtered = df_filtered[df_filtered['log_gdp'] >= GDP_THRESHOLD].copy()
    print(f"After wealth filter (log_gdp >= {GDP_THRESHOLD}): {len(df_filtered):,} rows")
    
    # Exclude Israel
    israel_count = (df_filtered['iso3'] == 'ISR').sum()
    df_filtered = df_filtered[df_filtered['iso3'] != 'ISR'].copy()
    print(f"After excluding Israel: {len(df_filtered):,} rows (removed {israel_count:,} ISR observations)")
    
    # Drop rows with missing TFR
    df_filtered = df_filtered.dropna(subset=['tfr'])
    print(f"After dropping missing TFR: {len(df_filtered):,} rows")
    
    print(f"\nTotal rows removed: {initial_n - len(df_filtered):,}")
    print(f"Final Modern Regime sample: {len(df_filtered):,} country-years")
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")
    
    # Show countries included
    countries = sorted(df_filtered['iso3'].unique())
    print(f"\nCountries included ({len(countries)}):")
    print(f"  {', '.join(countries)}")
    
    return df_filtered


def sigma_convergence_test(df):
    """
    Sigma-Convergence Test: Check if variance of TFR is decreasing over time.
    Groups by year and calculates variance (or standard deviation) of TFR.
    Runs regression: Variance ~ Year
    """
    print("\n" + "=" * 80)
    print("SIGMA-CONVERGENCE TEST")
    print("=" * 80)
    
    # Group by year and calculate variance and standard deviation
    yearly_stats = df.groupby('year')['tfr'].agg(['mean', 'std', 'var', 'count']).reset_index()
    yearly_stats.columns = ['year', 'mean_tfr', 'std_tfr', 'var_tfr', 'n_countries']
    
    print(f"\nYearly TFR Statistics:")
    print(f"{'Year':<8} {'Mean TFR':<12} {'Std Dev':<12} {'Variance':<12} {'N Countries':<12}")
    print("-" * 60)
    for _, row in yearly_stats.iterrows():
        print(f"{int(row['year']):<8} {row['mean_tfr']:<12.4f} {row['std_tfr']:<12.4f} {row['var_tfr']:<12.4f} {int(row['n_countries']):<12}")
    
    # Run regression: Variance ~ Year
    print("\n" + "-" * 80)
    print("Regression: Variance ~ Year")
    print("-" * 80)
    
    model = smf.ols('var_tfr ~ year', data=yearly_stats).fit()
    
    print(model.summary())
    
    # Extract key results
    slope = model.params['year']
    slope_se = model.bse['year']
    slope_pval = model.pvalues['year']
    intercept = model.params['Intercept']
    r_squared = model.rsquared
    
    print(f"\nKey Results:")
    print(f"  Slope (Variance ~ Year): {slope:.6f}")
    print(f"  Standard Error: {slope_se:.6f}")
    print(f"  P-value: {slope_pval:.6f}")
    print(f"  Intercept: {intercept:.6f}")
    print(f"  R-squared: {r_squared:.4f}")
    
    # Verdict
    is_converging = slope < 0 and slope_pval < 0.05
    
    print(f"\nSigma-Convergence Verdict:")
    if is_converging:
        print(f"  [OK] SIGMA-CONVERGENCE DETECTED")
        print(f"    Variance is decreasing over time (slope = {slope:.6f}, p = {slope_pval:.6f})")
        print(f"    Countries are becoming more alike (locking in)")
    else:
        if slope >= 0:
            print(f"  [X] NO SIGMA-CONVERGENCE")
            print(f"    Variance is not decreasing (slope = {slope:.6f})")
        else:
            print(f"  [X] NO SIGMA-CONVERGENCE")
            print(f"    Variance is decreasing but not significantly (slope = {slope:.6f}, p = {slope_pval:.6f})")
    
    return {
        'slope': slope,
        'slope_se': slope_se,
        'slope_pval': slope_pval,
        'intercept': intercept,
        'r_squared': r_squared,
        'is_converging': is_converging,
        'yearly_stats': yearly_stats,
        'model': model
    }


def stationarity_test(df):
    """
    Stationarity Test (ADF Test): Check if mean TFR is stationary.
    Calculates mean TFR by year (time series).
    Runs Augmented Dickey-Fuller test.
    """
    print("\n" + "=" * 80)
    print("STATIONARITY TEST (AUGMENTED DICKEY-FULLER)")
    print("=" * 80)
    
    # Calculate mean TFR by year (time series)
    yearly_means = df.groupby('year')['tfr'].mean().reset_index()
    yearly_means.columns = ['year', 'mean_tfr']
    yearly_means = yearly_means.sort_values('year')
    
    # Extract time series
    tfr_series = yearly_means['mean_tfr'].values
    
    print(f"\nTime Series (Mean TFR by Year):")
    print(f"  Length: {len(tfr_series)} years")
    print(f"  Years: {yearly_means['year'].min()} - {yearly_means['year'].max()}")
    print(f"  Mean: {np.mean(tfr_series):.4f}")
    print(f"  Std: {np.std(tfr_series):.4f}")
    print(f"  Min: {np.min(tfr_series):.4f}")
    print(f"  Max: {np.max(tfr_series):.4f}")
    
    print("\nFirst 10 years:")
    print(yearly_means.head(10).to_string(index=False))
    print("\nLast 10 years:")
    print(yearly_means.tail(10).to_string(index=False))
    
    # Run Augmented Dickey-Fuller test
    print("\n" + "-" * 80)
    print("Augmented Dickey-Fuller Test")
    print("-" * 80)
    
    adf_result = adfuller(tfr_series, autolag='AIC')
    
    adf_statistic = adf_result[0]
    adf_pvalue = adf_result[1]
    adf_critical_values = adf_result[4]
    adf_nlags = adf_result[2]
    
    print(f"\nADF Test Results:")
    print(f"  ADF Statistic: {adf_statistic:.6f}")
    print(f"  P-value: {adf_pvalue:.6f}")
    print(f"  Number of lags: {adf_nlags}")
    print(f"  Number of observations: {len(tfr_series) - adf_nlags}")
    print(f"\nCritical Values:")
    for level, value in adf_critical_values.items():
        print(f"    {level}: {value:.6f}")
    
    # Verdict
    is_stationary = adf_pvalue < 0.05
    
    print(f"\nStationarity Verdict:")
    if is_stationary:
        print(f"  [OK] STATIONARY (EQUILIBRIUM)")
        print(f"    P-value = {adf_pvalue:.6f} < 0.05")
        print(f"    The series is stationary - TFR is converging to an equilibrium")
    else:
        print(f"  [X] NON-STATIONARY (TREND)")
        print(f"    P-value = {adf_pvalue:.6f} >= 0.05")
        print(f"    The series has a unit root - TFR is trending (not converging)")
    
    return {
        'adf_statistic': adf_statistic,
        'adf_pvalue': adf_pvalue,
        'adf_critical_values': adf_critical_values,
        'adf_nlags': adf_nlags,
        'is_stationary': is_stationary,
        'yearly_means': yearly_means,
        'tfr_series': tfr_series
    }


def print_scientific_verdict(sigma_results, stationarity_results):
    """Print scientific verdict on whether to use 'Equilibrium' or 'Trend'."""
    print("\n" + "=" * 80)
    print("SCIENTIFIC VERDICT")
    print("=" * 80)
    
    sigma_slope = sigma_results['slope']
    sigma_pval = sigma_results['slope_pval']
    sigma_converging = sigma_results['is_converging']
    
    adf_pvalue = stationarity_results['adf_pvalue']
    is_stationary = stationarity_results['is_stationary']
    
    print("\n" + "=" * 80)
    print("SUMMARY OF TESTS")
    print("=" * 80)
    print(f"\n1. Sigma-Convergence Test:")
    print(f"   Variance slope: {sigma_slope:.6f}")
    print(f"   P-value: {sigma_pval:.6f}")
    print(f"   Result: {'Converging' if sigma_converging else 'Not Converging'}")
    
    print(f"\n2. Stationarity Test (ADF):")
    print(f"   ADF p-value: {adf_pvalue:.6f}")
    print(f"   Result: {'Stationary' if is_stationary else 'Non-Stationary'}")
    
    print("\n" + "=" * 80)
    print("SCIENTIFIC VERDICT: TERMINOLOGY")
    print("=" * 80)
    
    # Determine verdict
    if is_stationary and sigma_converging:
        verdict = "EQUILIBRIUM"
        explanation = """
STRONG SUPPORT FOR "EQUILIBRIUM":
- The ADF test indicates the series is STATIONARY (p < 0.05)
- Sigma-convergence test shows variance is DECREASING over time
- Both tests support the "Structural Equilibrium" claim
- You can use the term "Equilibrium" or "Convergence" scientifically
- RECOMMENDED TERM: "Structural Equilibrium"
"""
    elif is_stationary and not sigma_converging:
        verdict = "EQUILIBRIUM (WEAK)"
        explanation = """
MIXED EVIDENCE - LEAN TOWARD "EQUILIBRIUM":
- The ADF test indicates the series is STATIONARY (p < 0.05)
- However, sigma-convergence is not detected (variance not decreasing)
- The mean is stable, but countries are not becoming more alike
- You can use "Equilibrium" but should note the variance pattern
- RECOMMENDED TERM: "Equilibrium" (with caveat about variance)
"""
    elif not is_stationary and sigma_converging:
        verdict = "STRUCTURAL TREND"
        explanation = """
MIXED EVIDENCE - LEAN TOWARD "STRUCTURAL TREND":
- The ADF test indicates the series is NON-STATIONARY (p >= 0.05)
- However, sigma-convergence shows variance is decreasing
- The mean is trending, but countries are becoming more alike
- You should use "Structural Trend" but can note convergence in variance
- RECOMMENDED TERM: "Structural Trend" (with note about variance convergence)
"""
    else:
        verdict = "STRUCTURAL TREND"
        explanation = """
STRONG SUPPORT FOR "STRUCTURAL TREND":
- The ADF test indicates the series is NON-STATIONARY (p >= 0.05)
- Sigma-convergence test shows variance is NOT decreasing
- Both tests support the "Trending Downward" claim
- You should use the term "Structural Trend" rather than "Equilibrium"
- RECOMMENDED TERM: "Structural Trend"
"""
    
    print(explanation)
    
    print("\n" + "-" * 80)
    print("RECOMMENDED TERMINOLOGY:")
    print("-" * 80)
    if verdict == "EQUILIBRIUM":
        print("[OK] Use: 'Structural Equilibrium', 'Convergence', 'Stable Ceiling'")
        print("[X] Avoid: 'Structural Trend', 'Trending Downward', 'Non-Stationary Process'")
    elif verdict == "EQUILIBRIUM (WEAK)":
        print("[OK] Use: 'Equilibrium' (with caveat about variance)")
        print("  Or: 'Stable Mean with Persistent Variance'")
        print("[X] Avoid: 'Structural Trend'")
    elif verdict == "STRUCTURAL TREND":
        print("[OK] Use: 'Structural Trend', 'Trending Downward'")
        if sigma_converging:
            print("  (with note about variance convergence)")
        print("[X] Avoid: 'Equilibrium', 'Convergence', 'Stable Ceiling'")
    
    return verdict, explanation


def save_results(sigma_results, stationarity_results, verdict, explanation, df):
    """Save results to text file."""
    print("\n" + "=" * 80)
    print("Saving Results")
    print("=" * 80)
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("CONVERGENCE AND STATIONARITY TEST RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("This analysis tests whether TFR in the Modern Regime cluster is converging\n")
        f.write("to a structural equilibrium or simply trending downward.\n\n")
        
        f.write("Modern Regime Definition (matches Script 22a):\n")
        f.write(f"  - Democracy (v2x_libdem) >= {DEMOCRACY_THRESHOLD}\n")
        f.write(f"  - Wealth (log_gdp) >= {GDP_THRESHOLD}\n")
        f.write(f"  - Exclude Israel (iso3 != 'ISR')\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("SAMPLE CHARACTERISTICS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Observations: {len(df):,}\n")
        f.write(f"Countries: {df['iso3'].nunique()}\n")
        f.write(f"Year range: {df['year'].min()} - {df['year'].max()}\n")
        f.write(f"Countries included: {', '.join(sorted(df['iso3'].unique()))}\n\n")
        
        # Sigma-Convergence Results
        f.write("=" * 80 + "\n")
        f.write("SIGMA-CONVERGENCE TEST\n")
        f.write("=" * 80 + "\n\n")
        f.write("Tests if variance of TFR is decreasing over time.\n")
        f.write("Regression: Variance ~ Year\n\n")
        f.write(f"Slope: {sigma_results['slope']:.6f}\n")
        f.write(f"Standard Error: {sigma_results['slope_se']:.6f}\n")
        f.write(f"P-value: {sigma_results['slope_pval']:.6f}\n")
        f.write(f"R-squared: {sigma_results['r_squared']:.4f}\n\n")
        
        if sigma_results['is_converging']:
            f.write("Result: [OK] SIGMA-CONVERGENCE DETECTED\n")
            f.write("Variance is decreasing over time - countries are becoming more alike.\n\n")
        else:
            f.write("Result: [X] NO SIGMA-CONVERGENCE\n")
            f.write("Variance is not significantly decreasing over time.\n\n")
        
        # Stationarity Results
        f.write("=" * 80 + "\n")
        f.write("STATIONARITY TEST (AUGMENTED DICKEY-FULLER)\n")
        f.write("=" * 80 + "\n\n")
        f.write("Tests if mean TFR is stationary (equilibrium) or has a unit root (trend).\n\n")
        f.write(f"ADF Statistic: {stationarity_results['adf_statistic']:.6f}\n")
        f.write(f"P-value: {stationarity_results['adf_pvalue']:.6f}\n")
        f.write(f"Number of lags: {stationarity_results['adf_nlags']}\n")
        f.write(f"\nCritical Values:\n")
        for level, value in stationarity_results['adf_critical_values'].items():
            f.write(f"  {level}: {value:.6f}\n")
        f.write("\n")
        
        if stationarity_results['is_stationary']:
            f.write("Result: [OK] STATIONARY (EQUILIBRIUM)\n")
            f.write("The series is stationary - TFR is converging to an equilibrium.\n\n")
        else:
            f.write("Result: [X] NON-STATIONARY (TREND)\n")
            f.write("The series has a unit root - TFR is trending (not converging).\n\n")
        
        # Scientific Verdict
        f.write("=" * 80 + "\n")
        f.write("SCIENTIFIC VERDICT: TERMINOLOGY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Verdict: {verdict}\n\n")
        f.write(explanation)
        
        # Yearly statistics tables
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("YEARLY STATISTICS (VARIANCE)\n")
        f.write("=" * 80 + "\n\n")
        f.write(sigma_results['yearly_stats'].to_string(index=False))
        
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("YEARLY STATISTICS (MEAN TFR)\n")
        f.write("=" * 80 + "\n\n")
        f.write(stationarity_results['yearly_means'].to_string(index=False))
    
    print(f"[OK] Results saved to {OUTPUT_FILE}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("CONVERGENCE AND STATIONARITY TESTS")
    print("=" * 80)
    print("\nTesting whether TFR in the Modern Regime cluster is converging to")
    print("a structural equilibrium or simply trending downward.")
    print("(Using exact same Modern Regime definition as Script 22a)")
    
    # Load data
    df = load_data()
    
    # Filter to standard sample (N=2,989)
    df_standard = filter_to_standard_sample(df)
    
    # Filter to Modern Regime (matches Script 22a)
    df_modern = filter_modern_regime(df_standard)
    
    # Sigma-Convergence Test
    sigma_results = sigma_convergence_test(df_modern)
    
    # Stationarity Test (ADF)
    stationarity_results = stationarity_test(df_modern)
    
    # Scientific Verdict
    verdict, explanation = print_scientific_verdict(sigma_results, stationarity_results)
    
    # Save results
    save_results(sigma_results, stationarity_results, verdict, explanation, df_modern)
    
    print("\n" + "=" * 80)
    print("[OK] Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
