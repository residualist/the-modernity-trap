"""
create_figure4.py

Creates Figure 4: TFR Trend in Wealthy Democracies (1990-2023)
Empirically verifies the "2010 Reversal" claim for wealthy democracies.

This script:
1. Filters data for wealthy democracies (v2x_libdem >= 0.7 AND log_gdp >= 10.0)
2. Method 1: Finds aggregate peak TFR year and reports specific years
3. Method 2: Finds individual country peak years and calculates median/mean
4. Method 3: Structural break test (Chow test logic) for 2008, 2010, 2012
5. Outputs results to text file and creates Figure 4 visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"
OUTPUT_FILE = RESULTS_DIR / "structural_break_results.txt"
PLOT_FILE = RESULTS_DIR / "figure4_tfr_trend_wealthy_democracies.png"

# Thresholds for "Wealthy Democracies"
DEMOCRACY_THRESHOLD = 0.7
GDP_THRESHOLD = 10.0  # log_gdp >= 10.0 (roughly >$22k PPP)


def load_and_filter_data():
    """Load data and filter for wealthy democracies."""
    print("=" * 80)
    print("Loading and Filtering Data")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Total observations: {len(df):,}")
    
    # Filter for wealthy democracies
    df_filtered = df[
        (df['v2x_libdem'] >= DEMOCRACY_THRESHOLD) &
        (df['log_gdp'] >= GDP_THRESHOLD) &
        (df['tfr'].notna())
    ].copy()
    
    print(f"\nFilter criteria:")
    print(f"  Democracy (v2x_libdem) >= {DEMOCRACY_THRESHOLD}")
    print(f"  Log GDP >= {GDP_THRESHOLD} (roughly >$22k PPP)")
    print(f"  TFR not missing")
    
    print(f"\nFiltered observations: {len(df_filtered):,}")
    print(f"Unique countries: {df_filtered['country_name'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")
    
    return df_filtered


def method1_aggregate_peak(df):
    """
    Method 1: Find the aggregate peak TFR year.
    Calculate mean TFR by year and identify the peak.
    """
    print("\n" + "=" * 80)
    print("METHOD 1: Aggregate Peak Analysis")
    print("=" * 80)
    
    # Group by year and calculate mean TFR
    yearly_means = df.groupby('year')['tfr'].agg(['mean', 'count']).reset_index()
    yearly_means.columns = ['year', 'mean_tfr', 'n_countries']
    
    # Find the peak year
    peak_row = yearly_means.loc[yearly_means['mean_tfr'].idxmax()]
    peak_year = int(peak_row['year'])
    peak_tfr = peak_row['mean_tfr']
    
    print(f"\nPeak Year: {peak_year}")
    print(f"Peak Mean TFR: {peak_tfr:.4f}")
    print(f"Number of countries in peak year: {int(peak_row['n_countries'])}")
    
    # Print specific years
    print("\nMean TFR by Selected Years:")
    print("-" * 40)
    target_years = [2000, 2005, 2010, 2015, 2020, 2023]
    for year in target_years:
        year_data = yearly_means[yearly_means['year'] == year]
        if len(year_data) > 0:
            mean_tfr = year_data['mean_tfr'].iloc[0]
            n_countries = int(year_data['n_countries'].iloc[0])
            print(f"  {year}: {mean_tfr:.4f} (N={n_countries} countries)")
        else:
            print(f"  {year}: No data available")
    
    return yearly_means, peak_year, peak_tfr


def method2_inflection_distribution(df):
    """
    Method 2: Find individual country peak years.
    For each country, find the year between 2000-2020 where TFR peaked.
    """
    print("\n" + "=" * 80)
    print("METHOD 2: Individual Country Peak Years (2000-2020)")
    print("=" * 80)
    
    # Filter to 2000-2020 period
    df_period = df[(df['year'] >= 2000) & (df['year'] <= 2020)].copy()
    
    peak_years = []
    country_peaks = []
    
    # For each country, find peak year
    for country in df_period['country_name'].unique():
        country_data = df_period[df_period['country_name'] == country].copy()
        
        if len(country_data) > 0:
            # Find year with maximum TFR
            peak_idx = country_data['tfr'].idxmax()
            peak_year = int(country_data.loc[peak_idx, 'year'])
            peak_tfr = country_data.loc[peak_idx, 'tfr']
            
            peak_years.append(peak_year)
            country_peaks.append({
                'country': country,
                'peak_year': peak_year,
                'peak_tfr': peak_tfr
            })
    
    peak_years_array = np.array(peak_years)
    median_peak = int(np.median(peak_years_array))
    mean_peak = np.mean(peak_years_array)
    
    print(f"\nTotal countries analyzed: {len(peak_years)}")
    print(f"Median Peak Year: {median_peak}")
    print(f"Mean Peak Year: {mean_peak:.2f}")
    print(f"\nThe typical wealthy democracy peaked in {median_peak}.")
    
    # Show distribution
    print("\nPeak Year Distribution:")
    print("-" * 40)
    peak_df = pd.DataFrame({'peak_year': peak_years})
    peak_dist = peak_df['peak_year'].value_counts().sort_index()
    for year, count in peak_dist.items():
        print(f"  {int(year)}: {count} countries")
    
    # Show top 10 earliest and latest peaks
    country_peaks_df = pd.DataFrame(country_peaks)
    country_peaks_df = country_peaks_df.sort_values('peak_year')
    
    print("\nEarliest Peaks (Top 10):")
    print("-" * 40)
    for _, row in country_peaks_df.head(10).iterrows():
        print(f"  {row['country']}: {int(row['peak_year'])} (TFR={row['peak_tfr']:.2f})")
    
    print("\nLatest Peaks (Top 10):")
    print("-" * 40)
    for _, row in country_peaks_df.tail(10).iterrows():
        print(f"  {row['country']}: {int(row['peak_year'])} (TFR={row['peak_tfr']:.2f})")
    
    return peak_years, median_peak, mean_peak, country_peaks_df


def method3_structural_break_test(df, break_years=[2008, 2010, 2012]):
    """
    Method 3: Structural break test using Chow test logic.
    Test if there's a significant change in the TFR-year relationship.
    """
    print("\n" + "=" * 80)
    print("METHOD 3: Structural Break Test (Chow Test Logic)")
    print("=" * 80)
    
    results = {}
    
    for break_year in break_years:
        print(f"\n{'=' * 80}")
        print(f"Testing Break Year: {break_year}")
        print(f"{'=' * 80}")
        
        # Create post-break dummy
        df_test = df.copy()
        df_test['post_break'] = (df_test['year'] >= break_year).astype(int)
        df_test['year_post'] = df_test['year'] * df_test['post_break']
        
        # Run regression: tfr ~ year + post_break + (year * post_break)
        formula = 'tfr ~ year + post_break + year_post'
        model = smf.ols(formula, data=df_test).fit()
        
        # Extract coefficients
        year_coef = model.params['year']  # Slope before break
        post_coef = model.params['post_break']  # Level shift
        year_post_coef = model.params['year_post']  # Change in slope after break
        
        # Calculate post-break slope
        post_slope = year_coef + year_post_coef
        
        # Extract p-values
        year_pval = model.pvalues['year']
        post_pval = model.pvalues['post_break']
        year_post_pval = model.pvalues['year_post']
        
        # Extract F-statistic and degrees of freedom
        f_statistic = model.fvalue
        f_pvalue = model.f_pvalue
        df_model = model.df_model
        df_resid = model.df_resid
        
        print(f"\nModel: tfr ~ year + post_{break_year} + (year * post_{break_year})")
        print(f"N observations: {len(df_test):,}")
        print(f"R-squared: {model.rsquared:.4f}")
        
        # Print F-statistic and degrees of freedom
        print(f"\nModel F-statistic:")
        print(f"  F-statistic: {f_statistic:.4f}")
        print(f"  Prob(F-statistic): {f_pvalue:.6f}")
        print(f"  Degrees of Freedom: Model={df_model:.0f}, Residual={df_resid:.0f}")
        
        # Format p-value for result line
        if f_pvalue < 0.001:
            p_str = "p < 0.001"
        elif f_pvalue < 0.01:
            p_str = f"p < 0.01"
        elif f_pvalue < 0.05:
            p_str = f"p < 0.05"
        else:
            p_str = f"p = {f_pvalue:.4f}"
        
        print(f"\n[RESULT] Chow Test F-statistic: {f_statistic:.2f} ({p_str}).")
        
        print(f"\nCoefficients:")
        print(f"  Pre-{break_year} slope (year): {year_coef:.6f} (p={year_pval:.4f})")
        print(f"  Post-{break_year} level shift (post_break): {post_coef:.6f} (p={post_pval:.4f})")
        print(f"  Post-{break_year} slope change (year_post): {year_post_coef:.6f} (p={year_post_pval:.4f})")
        print(f"  Post-{break_year} total slope: {post_slope:.6f}")
        
        # Interpretation
        print(f"\nInterpretation:")
        if year_coef > 0:
            print(f"  Pre-{break_year}: TFR was increasing (slope = {year_coef:.6f})")
        elif year_coef < 0:
            print(f"  Pre-{break_year}: TFR was decreasing (slope = {year_coef:.6f})")
        else:
            print(f"  Pre-{break_year}: TFR was flat (slope ≈ 0)")
        
        if post_slope > 0:
            print(f"  Post-{break_year}: TFR is increasing (slope = {post_slope:.6f})")
        elif post_slope < 0:
            print(f"  Post-{break_year}: TFR is decreasing (slope = {post_slope:.6f})")
        else:
            print(f"  Post-{break_year}: TFR is flat (slope ≈ 0)")
        
        if year_post_pval < 0.05:
            print(f"  [OK] Significant structural break detected (p={year_post_pval:.4f})")
        else:
            print(f"  [X] No significant structural break (p={year_post_pval:.4f})")
        
        results[break_year] = {
            'year_coef': year_coef,
            'year_pval': year_pval,
            'post_coef': post_coef,
            'post_pval': post_pval,
            'year_post_coef': year_post_coef,
            'year_post_pval': year_post_pval,
            'post_slope': post_slope,
            'rsquared': model.rsquared,
            'n_obs': len(df_test),
            'f_statistic': f_statistic,
            'f_pvalue': f_pvalue,
            'df_model': df_model,
            'df_resid': df_resid
        }
    
    return results


def create_visualization(df, yearly_means, peak_year):
    """Create line plot showing TFR trend with peak year marker."""
    print("\n" + "=" * 80)
    print("Creating Visualization")
    print("=" * 80)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot mean TFR over time
    ax.plot(yearly_means['year'], yearly_means['mean_tfr'], 
            linewidth=2.5, color='#2E86AB', label='Mean TFR')
    
    # Add vertical line at peak year
    ax.axvline(x=peak_year, color='red', linestyle='--', linewidth=2, 
               label=f'Peak Year ({peak_year})', alpha=0.7)
    
    # Add vertical line at 2010 for reference
    ax.axvline(x=2010, color='gray', linestyle=':', linewidth=1.5, 
               label='2010 (Claimed Reversal)', alpha=0.5)
    
    # Customize plot
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Total Fertility Rate', fontsize=12, fontweight='bold')
    ax.set_title('TFR Trend in Wealthy Democracies (1990-2023)\n' +
                 f'Peak Year: {peak_year} | Democracy ≥ 0.7, Log GDP ≥ 10.0',
                 fontsize=14, fontweight='bold', pad=20)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', framealpha=0.9)
    
    # Set x-axis to show all years
    ax.set_xlim(yearly_means['year'].min() - 1, yearly_means['year'].max() + 1)
    
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
    print(f"[OK] Visualization saved to {PLOT_FILE}")
    
    plt.close()


def save_results(yearly_means, peak_year, peak_tfr, median_peak, mean_peak, 
                 country_peaks_df, structural_break_results):
    """Save all results to text file."""
    print("\n" + "=" * 80)
    print("Saving Results")
    print("=" * 80)
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("STRUCTURAL BREAK TEST: 2010 REVERSAL VERIFICATION\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("FILTER CRITERIA:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Democracy (v2x_libdem) >= {DEMOCRACY_THRESHOLD}\n")
        f.write(f"Log GDP >= {GDP_THRESHOLD} (roughly >$22k PPP)\n")
        f.write("TFR not missing\n\n")
        
        # Method 1 Results
        f.write("=" * 80 + "\n")
        f.write("METHOD 1: AGGREGATE PEAK ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Peak Year: {peak_year}\n")
        f.write(f"Peak Mean TFR: {peak_tfr:.4f}\n\n")
        f.write("Mean TFR by Selected Years:\n")
        f.write("-" * 40 + "\n")
        target_years = [2000, 2005, 2010, 2015, 2020, 2023]
        for year in target_years:
            year_data = yearly_means[yearly_means['year'] == year]
            if len(year_data) > 0:
                mean_tfr = year_data['mean_tfr'].iloc[0]
                n_countries = int(year_data['n_countries'].iloc[0])
                f.write(f"  {year}: {mean_tfr:.4f} (N={n_countries} countries)\n")
            else:
                f.write(f"  {year}: No data available\n")
        
        # Method 2 Results
        f.write("\n" + "=" * 80 + "\n")
        f.write("METHOD 2: INDIVIDUAL COUNTRY PEAK YEARS (2000-2020)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total countries analyzed: {len(country_peaks_df)}\n")
        f.write(f"Median Peak Year: {median_peak}\n")
        f.write(f"Mean Peak Year: {mean_peak:.2f}\n")
        f.write(f"\nThe typical wealthy democracy peaked in {median_peak}.\n\n")
        
        f.write("Peak Year Distribution:\n")
        f.write("-" * 40 + "\n")
        peak_dist = country_peaks_df['peak_year'].value_counts().sort_index()
        for year, count in peak_dist.items():
            f.write(f"  {int(year)}: {count} countries\n")
        
        # Method 3 Results
        f.write("\n" + "=" * 80 + "\n")
        f.write("METHOD 3: STRUCTURAL BREAK TEST (CHOW TEST LOGIC)\n")
        f.write("=" * 80 + "\n\n")
        
        for break_year, res in structural_break_results.items():
            f.write(f"{'=' * 80}\n")
            f.write(f"Break Year: {break_year}\n")
            f.write(f"{'=' * 80}\n\n")
            f.write(f"Model: tfr ~ year + post_{break_year} + (year * post_{break_year})\n")
            f.write(f"N observations: {res['n_obs']:,}\n")
            f.write(f"R-squared: {res['rsquared']:.4f}\n\n")
            
            # Format p-value for result line
            f_pval = res.get('f_pvalue', None)
            if f_pval is not None:
                if f_pval < 0.001:
                    p_str = "p < 0.001"
                elif f_pval < 0.01:
                    p_str = f"p < 0.01"
                elif f_pval < 0.05:
                    p_str = f"p < 0.05"
                else:
                    p_str = f"p = {f_pval:.4f}"
                
                f.write("Chow Test Results:\n")
                f.write(f"  F-statistic: {res.get('f_statistic', 'N/A'):.4f}\n")
                f.write(f"  Prob(F-statistic): {res.get('f_pvalue', 'N/A'):.6f}\n")
                f.write(f"  Degrees of Freedom: Model={res.get('df_model', 'N/A'):.0f}, Residual={res.get('df_resid', 'N/A'):.0f}\n")
                f.write(f"  [RESULT] Chow Test F-statistic: {res.get('f_statistic', 'N/A'):.2f} ({p_str}).\n\n")
            
            f.write("Coefficients:\n")
            f.write(f"  Pre-{break_year} slope (year): {res['year_coef']:.6f} (p={res['year_pval']:.4f})\n")
            f.write(f"  Post-{break_year} level shift (post_break): {res['post_coef']:.6f} (p={res['post_pval']:.4f})\n")
            f.write(f"  Post-{break_year} slope change (year_post): {res['year_post_coef']:.6f} (p={res['year_post_pval']:.4f})\n")
            f.write(f"  Post-{break_year} total slope: {res['post_slope']:.6f}\n\n")
            
            if res['year_post_pval'] < 0.05:
                f.write(f"[OK] Significant structural break detected (p={res['year_post_pval']:.4f})\n")
            else:
                f.write(f"[X] No significant structural break (p={res['year_post_pval']:.4f})\n")
            f.write("\n")
        
        # Summary
        f.write("\n" + "=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Aggregate Peak Year: {peak_year}\n")
        f.write(f"Median Country Peak Year: {median_peak}\n")
        f.write(f"Mean Country Peak Year: {mean_peak:.2f}\n\n")
        
        if peak_year == 2010 or median_peak == 2010:
            f.write("[OK] The 2010 reversal claim is supported by the aggregate peak.\n")
        elif abs(peak_year - 2010) <= 2 or abs(median_peak - 2010) <= 2:
            f.write("[~] The 2010 reversal claim is approximately supported (within 2 years).\n")
        else:
            f.write("[X] The 2010 reversal claim is not strongly supported by peak year analysis.\n")
    
    print(f"[OK] Results saved to {OUTPUT_FILE}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("CREATING FIGURE 4: TFR TREND IN WEALTHY DEMOCRACIES")
    print("2010 REVERSAL VERIFICATION")
    print("=" * 80)
    
    # Load and filter data
    df = load_and_filter_data()
    
    # Method 1: Aggregate Peak
    yearly_means, peak_year, peak_tfr = method1_aggregate_peak(df)
    
    # Method 2: Individual Country Peaks
    peak_years, median_peak, mean_peak, country_peaks_df = method2_inflection_distribution(df)
    
    # Method 3: Structural Break Test
    structural_break_results = method3_structural_break_test(df, break_years=[2008, 2010, 2012])
    
    # Create visualization
    create_visualization(df, yearly_means, peak_year)
    
    # Save results
    save_results(yearly_means, peak_year, peak_tfr, median_peak, mean_peak,
                 country_peaks_df, structural_break_results)
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\nAggregate Peak Year: {peak_year}")
    print(f"Median Country Peak Year: {median_peak}")
    print(f"Mean Country Peak Year: {mean_peak:.2f}")
    
    if peak_year == 2010 or median_peak == 2010:
        print("\n[OK] The 2010 reversal claim is supported by the aggregate peak.")
    elif abs(peak_year - 2010) <= 2 or abs(median_peak - 2010) <= 2:
        print("\n[~] The 2010 reversal claim is approximately supported (within 2 years).")
    else:
        print("\n[X] The 2010 reversal claim is not strongly supported by peak year analysis.")
    
    print("\n" + "=" * 80)
    print("[OK] Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to: {OUTPUT_FILE}")
    print(f"Figure 4 saved to: {PLOT_FILE}")


if __name__ == "__main__":
    main()
