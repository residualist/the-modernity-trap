"""
20_final_figure_generation.py

Generates the 4 final figures for the paper using the EXACT same restricted sample (N=2,989)
as the final regression table. Each figure is saved with a filename indicating its order
in the manuscript.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter errors
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Try to import adjust_text, fall back to manual annotation if not available
try:
    from adjustText import adjust_text
    HAS_ADJUST_TEXT = True
except ImportError:
    HAS_ADJUST_TEXT = False
    print("Warning: adjust_text not available. Using manual annotation.")

# Configuration (release: figures go to release/figures/)
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
FIGS_DIR = _RELEASE_ROOT / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"


def load_and_filter_data():
    """
    Load data and apply listwise deletion to get the exact same sample as regression table.
    Returns filtered dataframe with Modernity Index created.
    """
    print("=" * 80)
    print("Loading and Filtering Data")
    print("=" * 80)
    
    # Load data
    df = pd.read_csv(INPUT_FILE)
    print(f"Initial observations: {len(df):,}")
    
    # Define model variables
    model_vars = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
    
    # Apply listwise deletion
    df_filtered = df[model_vars + ['year', 'iso3', 'country_name']].dropna()
    
    print(f"\nAfter listwise deletion: {len(df_filtered):,} observations")
    print(f"Expected: ~2,989")
    
    # Assert N is roughly correct
    assert 2980 <= len(df_filtered) <= 3000, f"Unexpected sample size: {len(df_filtered)}"
    
    # Create Modernity Index using PCA
    print("\n" + "=" * 80)
    print("Creating Modernity Index (PCA)")
    print("=" * 80)
    
    modernity_vars = ['log_gdp', 'urbanization', 'fem_edu']
    X = df_filtered[modernity_vars].values
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Run PCA
    pca = PCA(n_components=1)
    pc1_scores = pca.fit_transform(X_scaled).flatten()
    
    # Ensure positive correlation with log_gdp
    correlation = np.corrcoef(pc1_scores, df_filtered['log_gdp'].values)[0, 1]
    if correlation < 0:
        pc1_scores = -pc1_scores
    
    df_filtered['modernity_index'] = pc1_scores
    
    print(f"Modernity Index created (correlation with log_gdp: {np.corrcoef(df_filtered['modernity_index'], df_filtered['log_gdp'])[0,1]:.4f})")
    
    return df_filtered


def create_figure1_scope_justification(df):
    """
    Figure 2: The Scope Condition Defense (Infographic)
    Belongs to Section: 2.2 Sample and Variables
    Re-uses logic from script 19
    """
    print("\n" + "=" * 80)
    print("Creating Figure 2: Scope Condition Defense")
    print("=" * 80)
    
    # Partition data (for comparison)
    model_vars = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
    
    # Load full dataset for comparison
    df_full = pd.read_csv(INPUT_FILE)
    mask_complete = df_full[model_vars].notna().all(axis=1)
    df_kept = df_full[mask_complete].copy()
    df_dropped = df_full[~mask_complete].copy()
    
    df_kept['Status'] = 'Final Sample (Modern)'
    df_dropped['Status'] = 'Excluded (Pre-Modern/Missing Data)'
    
    # Setup figure
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('white')
    
    # Panel A: Missing Data
    missing_counts = df_dropped[model_vars].isna().sum().sort_values(ascending=True)
    colors = ['#3498DB' if var != 'fem_edu' else '#E74C3C' for var in missing_counts.index]
    bars = axes[0].barh(range(len(missing_counts)), missing_counts.values, color=colors, alpha=0.8)
    axes[0].set_yticks(range(len(missing_counts)))
    axes[0].set_yticklabels(missing_counts.index, fontsize=10)
    axes[0].set_xlabel('Number of Missing Observations', fontsize=11, fontweight='bold')
    axes[0].set_title('A. Primary Reason for Exclusion: Missing Education Data', 
                     fontsize=12, fontweight='bold', pad=15)
    for i, (idx, val) in enumerate(missing_counts.items()):
        axes[0].text(val + 50, i, f'{int(val):,}', va='center', fontsize=9, fontweight='bold')
    axes[0].grid(axis='x', alpha=0.3, linestyle='--')
    axes[0].set_axisbelow(True)
    
    # Panel B: Structural Differences
    compare_vars = ['log_gdp', 'v2x_libdem', 'year']
    df_combined = pd.concat([df_kept[compare_vars + ['Status']], 
                             df_dropped[compare_vars + ['Status']]], ignore_index=True)
    for var in compare_vars:
        mean_val = df_combined[var].mean()
        std_val = df_combined[var].std()
        df_kept[f'{var}_z'] = (df_kept[var] - mean_val) / std_val
        df_dropped[f'{var}_z'] = (df_dropped[var] - mean_val) / std_val
    
    plot_data = []
    for status, df_group in [('Final Sample (Modern)', df_kept), 
                             ('Excluded (Pre-Modern/Missing Data)', df_dropped)]:
        for var in compare_vars:
            z_var = f'{var}_z'
            values = df_group[z_var].dropna()
            for val in values:
                plot_data.append({
                    'Status': status,
                    'Variable': var.replace('_', ' ').title(),
                    'Z-Score': val
                })
    
    df_plot = pd.DataFrame(plot_data)
    sns.boxplot(data=df_plot, x='Variable', y='Z-Score', hue='Status', ax=axes[1],
                palette=['#3498DB', '#E74C3C'], width=0.6)
    axes[1].set_title('B. Structural Differences (Standardized)', 
                     fontsize=12, fontweight='bold', pad=15)
    axes[1].set_ylabel('Z-Score (Deviation from Global Mean)', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('')
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    axes[1].set_axisbelow(True)
    axes[1].legend(title='', loc='upper right', framealpha=0.9, fontsize=9)
    
    # Panel C: Fertility Regimes
    sns.kdeplot(data=df_kept, x='tfr', label='Final Sample (Modern)', 
                fill=True, alpha=0.6, color='#3498DB', ax=axes[2], linewidth=2)
    sns.kdeplot(data=df_dropped, x='tfr', label='Excluded (Pre-Modern/Missing Data)', 
                fill=True, alpha=0.6, color='#E74C3C', ax=axes[2], linewidth=2)
    axes[2].axvline(x=2.1, color='green', linestyle='--', linewidth=2, alpha=0.7, 
                   label='Replacement Level (2.1)')
    axes[2].axvline(x=1.6, color='orange', linestyle='--', linewidth=2, alpha=0.7, 
                   label='Pre-2010 Plateau (1.6)')
    axes[2].set_title('C. Distinct Fertility Regimes', 
                     fontsize=12, fontweight='bold', pad=15)
    axes[2].set_xlabel('Total Fertility Rate (children per woman)', fontsize=11, fontweight='bold')
    axes[2].set_ylabel('Density', fontsize=11, fontweight='bold')
    axes[2].grid(alpha=0.3, linestyle='--')
    axes[2].set_axisbelow(True)
    axes[2].legend(loc='upper right', framealpha=0.9, fontsize=9)
    
    # Global title
    fig.suptitle('Figure 2: Justifying the Scope Condition: Excluding Pre-Modern Contexts Improves Theoretical Validity',
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(FIGS_DIR / "Figure_2_Scope_Justification.png", dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"[OK] Figure 2 saved to {FIGS_DIR}/Figure_2_Scope_Justification.png")
    plt.close()

def create_figure2_tfr_trends(df):
    """
    Figure 1: The Structural Break (Time Series) with Variance Compression
    Belongs to Section: 1.3 Intro (The Hook)
    Plot average TFR over time comparing "Modern Regime" vs "Rest of World"
    **UPDATED: Shows variance compression (ribbon plot) using exact same logic as 22b_convergence_test.py**
    
    IMPORTANT: Reloads data and applies exact same filtering sequence as 22b_convergence_test.py:
    1. Filter to standard sample (4 vars: tfr, v2x_libdem, log_gdp, female_labor_force)
    2. Filter to Modern Regime (v2x_libdem >= 0.7, log_gdp >= 10.0, exclude ISR)
    3. Filter for year >= 2000 (for plotting)
    """
    print("\n" + "=" * 80)
    print("Creating Figure 1: TFR Trends with Variance Compression (2000-2023)")
    print("=" * 80)
    print("Using EXACT same filtering sequence as 22b_convergence_test.py:")
    print("  1. Standard sample: tfr, v2x_libdem, log_gdp, female_labor_force")
    print("  2. Modern Regime: v2x_libdem >= 0.7, log_gdp >= 10.0, exclude ISR")
    print("  3. Year >= 2000 (for plotting)")
    
    # Reload data fresh to match Script 22b filtering sequence
    df_full = pd.read_csv(INPUT_FILE)
    
    # Step 1: Filter to standard sample (matches 22b_convergence_test.py filter_to_standard_sample)
    required_vars = ['tfr', 'v2x_libdem', 'log_gdp', 'female_labor_force']
    df_standard = df_full[required_vars + ['year', 'iso3']].dropna(subset=required_vars)
    print(f"\nAfter standard sample filter: {len(df_standard):,} observations")
    
    # Step 2: Filter to Modern Regime (matches 22b_convergence_test.py filter_modern_regime)
    df_modern_regime_full = df_standard[
        (df_standard['v2x_libdem'] >= 0.7) &
        (df_standard['log_gdp'] >= 10.0) &
        (df_standard['iso3'] != 'ISR')
    ].copy()
    df_modern_regime_full = df_modern_regime_full.dropna(subset=['tfr'])
    print(f"After Modern Regime filter: {len(df_modern_regime_full):,} observations")
    
    # Calculate sigma-convergence test on FULL dataset (all years, matches 22b_convergence_test.py)
    # This must be done BEFORE filtering to year >= 2000
    sigma_beta = None
    sigma_pval = None
    if len(df_modern_regime_full) > 0:
        # Group by year and calculate variance (matches 22b_convergence_test.py exactly)
        yearly_stats_full = df_modern_regime_full.groupby('year')['tfr'].agg(['mean', 'std', 'var', 'count']).reset_index()
        yearly_stats_full.columns = ['year', 'mean_tfr', 'std_tfr', 'var_tfr', 'n_countries']
        
        if len(yearly_stats_full) > 2:  # Need at least 3 observations for regression
            # Run regression: Variance ~ Year (on ALL years, not just 2000+)
            model_sigma = smf.ols('var_tfr ~ year', data=yearly_stats_full).fit()
            sigma_beta = model_sigma.params['year']
            sigma_pval = model_sigma.pvalues['year']
    
    # Step 3: Filter for year >= 2000 (for plotting only)
    df_modern_regime = df_modern_regime_full[df_modern_regime_full['year'] >= 2000].copy()
    
    # Rest of World: everything else from standard sample, year >= 2000
    df_rest = df_standard[
        ~((df_standard['v2x_libdem'] >= 0.7) &
          (df_standard['log_gdp'] >= 10.0) &
          (df_standard['iso3'] != 'ISR'))
    ].copy()
    df_rest = df_rest[df_rest['year'] >= 2000].copy()
    
    # Add group labels
    df_modern_regime['group'] = 'Modern Regime (≥0.7 Dem, ≥10.0 GDP)'
    df_rest['group'] = 'Rest of World'
    
    # Combine for plotting
    df_plot_labeled = pd.concat([df_modern_regime, df_rest], ignore_index=True)
    
    # Calculate yearly statistics: mean, std, var, count (matches 22b_convergence_test.py)
    yearly_stats = df_plot_labeled.groupby(['year', 'group'])['tfr'].agg(['mean', 'std', 'var', 'count']).reset_index()
    
    # Separate Modern Regime and Rest of World
    modern_regime_data = yearly_stats[yearly_stats['group'] == 'Modern Regime (≥0.7 Dem, ≥10.0 GDP)'].copy()
    rest_data = yearly_stats[yearly_stats['group'] == 'Rest of World'].copy()
    
    # Calculate variance compression for Modern Regime group
    # Get 2010 and 2023 data (2010 is the structural break point)
    modern_2010 = modern_regime_data[modern_regime_data['year'] == 2010]
    modern_2023 = modern_regime_data[modern_regime_data['year'] == 2023]
    
    if len(modern_2010) > 0 and len(modern_2023) > 0:
        # Use direct variance calculation (var column), not std^2
        var_2010 = modern_2010['var'].iloc[0]
        var_2023 = modern_2023['var'].iloc[0]
        
        if not pd.isna(var_2010) and not pd.isna(var_2023) and var_2010 > 0:
            compression_pct = (1 - var_2023 / var_2010) * 100
        else:
            compression_pct = None
            var_2010 = None
            var_2023 = None
    else:
        compression_pct = None
        var_2010 = None
        var_2023 = None
    
    # Note: sigma-convergence test was already calculated above on full dataset (all years)
    # This matches Script 22b which uses all years (1990-2023), not just 2000-2023
    
    # Setup figure
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot ribbon for Modern Regime group (mean ± 1 std)
    if len(modern_regime_data) > 0:
        years_mr = modern_regime_data['year'].values
        mean_mr = modern_regime_data['mean'].values
        std_mr = modern_regime_data['std'].values
        
        # Fill between mean ± 1 std (ribbon)
        ax.fill_between(years_mr, 
                        mean_mr - std_mr, 
                        mean_mr + std_mr,
                        alpha=0.2, color='#3498DB', 
                        label='Modern Regime ±1σ (Variance Band)')
        
        # Plot mean line (bold, on top)
        ax.plot(years_mr, mean_mr, 
                linewidth=3, label='Modern Regime (≥0.7 Dem, ≥10.0 GDP)', 
                color='#3498DB', marker='o', markersize=5, zorder=10)
    
    # Plot Rest of World as simple line (no ribbon)
    if len(rest_data) > 0:
        ax.plot(rest_data['year'], rest_data['mean'], 
                linewidth=3, label='Rest of World', 
                color='#E74C3C', marker='o', markersize=5)
    
    # Add reference lines
    ax.axhline(y=2.1, color='green', linestyle='--', linewidth=1.5, alpha=0.9, label='Replacement (2.1)')
    ax.axhline(y=1.6, color='orange', linestyle='--', linewidth=1.5, alpha=0.9, label='Pre-2010 Plateau (1.6)')
    
    # Add vertical line at 2010 (structural break)
    ax.axvline(x=2010, color='gray', linestyle=':', linewidth=2, alpha=0.8, label='2010 Reversal')
    
    # Add structural break text
    ax.text(2010.5, 2.4, "Structural Break (2010)", fontsize=11, color='gray', fontweight='bold')
    
    # Add variance compression annotation
    if compression_pct is not None and var_2010 is not None and var_2023 is not None:
        # Count unique countries in Modern Regime
        n_countries = df_modern_regime_full['iso3'].nunique()
        
        # Format p-value for display
        if sigma_pval is not None:
            if sigma_pval < 0.001:
                pval_str = "p < 0.001"
            else:
                pval_str = f"p = {sigma_pval:.3f}"
            
            # Format beta coefficient
            if sigma_beta is not None:
                beta_str = f"{sigma_beta:.4f}"
            else:
                beta_str = "N/A"
            
            annotation_text = (
                f"Variance Compression: {compression_pct:.1f}***\n"
                f"$\\sigma^2_{{2010}} = {var_2010:.3f} \\to \\sigma^2_{{2023}} = {var_2023:.3f}$\n"
                f"($\\sigma$-convergence $\\beta$ = {beta_str}, {pval_str})\n"
                f"N = {n_countries} countries (Modern Regime)"
            )
        else:
            annotation_text = (
                f"Variance Compression: {compression_pct:.1f}%\n"
                f"$\\sigma^2_{{2010}} = {var_2010:.3f} \\to \\sigma^2_{{2023}} = {var_2023:.3f}$\n"
                f"N = {n_countries} countries (Modern Regime)"
            )
        
        ax.text(0.02, 0.05, annotation_text,
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                verticalalignment='bottom', horizontalalignment='left',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8, edgecolor='black'),
                family='serif')
    
    # Customize
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Total Fertility Rate', fontsize=12, fontweight='bold')
    ax.set_title('Figure 1: The Structural Break & Variance Compression\nTFR Trends (2000-2023)',
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', framealpha=0.95, fontsize=10)
    
    # Set axis limits (Zoom to relevant data)
    ax.set_xlim(2000, 2023)
    ax.set_ylim(0.5, 3.5)
    
    plt.tight_layout()
    # Save as Figure 1
    plt.savefig(FIGS_DIR / "Figure_1_TFR_Trends.png", dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"[OK] Figure 1 saved to {FIGS_DIR}/Figure_1_TFR_Trends.png")
    
    # Print variance compression statistics
    if compression_pct is not None:
        print(f"\nVariance Compression Statistics (matches 22b_convergence_test.py):")
        print(f"  var(2010): {var_2010:.4f} (should match: 0.0689)")
        print(f"  var(2023): {var_2023:.4f} (should match: 0.0206)")
        print(f"  Compression: {compression_pct:.1f}%")
        
        if sigma_beta is not None and sigma_pval is not None:
            print(f"  sigma-convergence beta: {sigma_beta:.6f}")
            print(f"  sigma-convergence p-value: {sigma_pval:.6f}")
        
        # Verify match with Script 22b
        if abs(var_2010 - 0.0689) < 0.001 and abs(var_2023 - 0.0206) < 0.001:
            print("  [OK] Variance values match Script 22b!")
        else:
            print("  ⚠ WARNING: Variance values do not match Script 22b")
            print(f"    Expected: var(2010)=0.0689, var(2023)=0.0206")
    
    plt.close()

def create_figure1_scope_justification(df):
    """
    Figure 2: The Scope Condition Defense (Infographic)
    Belongs to Section: 2.2 Sample and Variables
    """
    print("\n" + "=" * 80)
    print("Creating Figure 2: Scope Condition Defense")
    print("=" * 80)
    
    # Load full dataset for comparison
    df_full = pd.read_csv(INPUT_FILE)
    model_vars = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
    mask_complete = df_full[model_vars].notna().all(axis=1)
    df_kept = df_full[mask_complete].copy()
    df_dropped = df_full[~mask_complete].copy()
    
    df_kept['Status'] = 'Final Sample (Modern)'
    df_dropped['Status'] = 'Excluded (Pre-Modern/Missing Data)'
    
    # Setup figure
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Panel A: Missing Data
    missing_counts = df_dropped[model_vars].isna().sum().sort_values(ascending=True)
    colors = ['#3498DB' if var != 'fem_edu' else '#E74C3C' for var in missing_counts.index]
    axes[0].barh(range(len(missing_counts)), missing_counts.values, color=colors, alpha=0.8)
    axes[0].set_yticks(range(len(missing_counts)))
    axes[0].set_yticklabels(missing_counts.index, fontsize=10)
    axes[0].set_xlabel('Number of Missing Observations', fontsize=11, fontweight='bold')
    axes[0].set_title('A. Primary Reason for Exclusion', fontsize=12, fontweight='bold', pad=15)
    
    # Panel B: Structural Differences
    compare_vars = ['log_gdp', 'v2x_libdem', 'year']
    df_combined = pd.concat([df_kept[compare_vars + ['Status']], 
                             df_dropped[compare_vars + ['Status']]], ignore_index=True)
    
    # Standardize
    for var in compare_vars:
        mean_val = df_combined[var].mean()
        std_val = df_combined[var].std()
        df_combined[f'{var}_z'] = (df_combined[var] - mean_val) / std_val
        
    melted = df_combined.melt(id_vars='Status', value_vars=[f'{v}_z' for v in compare_vars])
    sns.boxplot(data=melted, x='variable', y='value', hue='Status', ax=axes[1],
                palette=['#3498DB', '#E74C3C'], width=0.6)
    
    axes[1].set_title('B. Structural Differences (Standardized)', fontsize=12, fontweight='bold', pad=15)
    axes[1].set_xticklabels(['Wealth', 'Democracy', 'Year'])
    axes[1].set_ylabel('Z-Score')
    
    # Panel C: Fertility Regimes
    sns.kdeplot(data=df_kept, x='tfr', label='Final Sample', fill=True, color='#3498DB', ax=axes[2])
    sns.kdeplot(data=df_dropped, x='tfr', label='Excluded', fill=True, color='#E74C3C', ax=axes[2])
    axes[2].set_title('C. Distinct Fertility Regimes', fontsize=12, fontweight='bold', pad=15)
    axes[2].legend()
    
    plt.suptitle('Figure 2: Justifying the Scope Condition (N=2,989)', fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "Figure_2_Scope_Justification.png", dpi=300, bbox_inches='tight')
    print(f"[OK] Figure 2 saved to {FIGS_DIR}/Figure_2_Scope_Justification.png")
    plt.close()


def create_figure3_trilemma_scatter(df):
    """
    Figure 3: The Trilemma (Scatterplot)
    Belongs to Section: 3.2 The Synchronized Decline
    X=Democracy, Y=TFR, Color by Log GDP
    Labels 7 archetypes with optimized positioning.
    """
    print("\n" + "=" * 80)
    print("Creating Figure 3: Trilemma Scatterplot (Optimized Labels)")
    print("=" * 80)

    # Setup figure (15% larger for publication)
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(14, 9))

    # Create scatterplot (20% larger points)
    scatter = ax.scatter(df['v2x_libdem'], df['tfr'],
                         c=df['log_gdp'], cmap='viridis',
                         s=72, alpha=0.6, edgecolors='black', linewidth=0.5)

    # Add regression line
    z = np.polyfit(df['v2x_libdem'], df['tfr'], 1)
    p = np.poly1d(z)
    ax.plot(df['v2x_libdem'].sort_values(), p(df['v2x_libdem'].sort_values()),
           "r--", alpha=0.8, linewidth=2.5, label='Fit Line')

    # Add reference lines (50% thicker, 0.9 alpha for high contrast)
    ax.axhline(y=2.1, color='green', linestyle='--', linewidth=2.25, alpha=0.9, label='Replacement (2.1)')
    ax.axhline(y=1.6, color='orange', linestyle='--', linewidth=2.25, alpha=0.9, label='Pre-2010 Plateau (1.6)')

    # Define archetypes to label
    archetypes = {
        'ISR': 'The Exception',
        'KOR': 'The Economic Trap',
        'CHN': 'The Authoritarian Trap',
        'FRA': 'The Policy Plateau',
        'SWE': 'The Modernity Peak',
        'HUN': 'The Illiberal Attempt',
        'USA': 'The Baseline'
    }

    # Find data points to label
    for iso3, label_text in archetypes.items():
        # Get data for this country
        country_data = df[df['iso3'] == iso3]
        if len(country_data) == 0:
            continue

        # Get the most recent observation
        point = country_data.sort_values('year').iloc[-1]
        x, y = point['v2x_libdem'], point['tfr']

        # Highlight the point with a yellow star (20% larger)
        ax.scatter(x, y, s=300, color='yellow', edgecolors='black',
                   linewidth=1.5, zorder=10, marker='*')

        # OPTIMIZED POSITIONS (xytext is offset in points)
        if iso3 == 'ISR':   xytext = (0, 25)     # Straight Up
        elif iso3 == 'CHN': xytext = (40, 10)    # Right
        elif iso3 == 'KOR': xytext = (-50, 22)   # Left & Up
        elif iso3 == 'USA': xytext = (-90, -5)   # Far Left (MORE SPACE)
        elif iso3 == 'FRA': xytext = (30, 30)    # Top Right
        elif iso3 == 'SWE': xytext = (-10, -45)  # Bottom
        elif iso3 == 'HUN': xytext = (-30, 40)   # High Top Left
        else:               xytext = (20, 20)

        # Draw the label (increased font size: 11pt)
        ax.annotate(f"{iso3}\n{label_text}",
                    xy=(x, y), xytext=xytext,
                    textcoords='offset points',
                    fontsize=11, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.8, ec='black'),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2', color='black', lw=1.5))

    # Colorbar (increased font size: 14pt)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Log GDP per Capita', fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=12)

    # Customize (increased font sizes)
    ax.set_xlabel('Liberal Democracy Index (v2x_libdem)', fontsize=15, fontweight='bold')
    ax.set_ylabel('Total Fertility Rate (children per woman)', fontsize=15, fontweight='bold')
    ax.set_title('Figure 3: The Modernity-Fertility Relationship (N=2,989)',
                 fontsize=18, fontweight='bold', pad=20)
    
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', framealpha=0.9, fontsize=12)

    # Save
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "Figure_3_Trilemma_Scatter.png", dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"[OK] Figure 3 saved to {FIGS_DIR}/Figure_3_Trilemma_Scatter.png")
    plt.close()


def create_figure4_interaction_cushion(df):
    """
    Figure 4: The Cushion Effect (Empirical Interaction Plot)
    Belongs to Section: 3.4 The Cushion Effect
    **EMPIRICAL VERSION**: Overlays actual data points behind predicted interaction curves
    to prove the model fits the reality.
    """
    print("\n" + "=" * 80)
    print("Creating Figure 4: Interaction Cushion Effect (Empirical)")
    print("=" * 80)
    
    # Run interaction model (Model 5, matches Table 2A - country-clustered SEs)
    formula = 'tfr ~ v2x_libdem * modernity_index + C(year)'
    model = smf.ols(formula, data=df).fit(
        cov_type='cluster',
        cov_kwds={'groups': df['iso3']},
    )
    
    # Extract interaction p-value
    interaction_coef = model.params.get('v2x_libdem:modernity_index', None)
    interaction_pval = model.pvalues.get('v2x_libdem:modernity_index', None)
    
    if interaction_pval is not None:
        if interaction_pval < 0.001:
            pval_str = "p < 0.001"
        elif interaction_pval < 0.01:
            pval_str = "p < 0.01"
        elif interaction_pval < 0.05:
            pval_str = f"p = {interaction_pval:.3f}"  # e.g. p = 0.020 (clustered SE)
        else:
            pval_str = f"p = {interaction_pval:.3f}"
    else:
        pval_str = "N/A"
    
    # Define High Democracy (90th percentile) and Low Democracy (10th percentile)
    high_dem = df['v2x_libdem'].quantile(0.90)
    low_dem = df['v2x_libdem'].quantile(0.10)
    
    print(f"High Democracy (90th percentile): {high_dem:.3f}")
    print(f"Low Democracy (10th percentile): {low_dem:.3f}")
    
    # Prediction Data: Create range of modernity_index values (Model 5 has no female_labor_force)
    mod_range = np.linspace(df['modernity_index'].min(), df['modernity_index'].max(), 100)
    median_yr = int(df['year'].median())
    
    # Create prediction dataframes for High and Low Democracy
    pred_data_high = pd.DataFrame({
        'modernity_index': mod_range,
        'v2x_libdem': high_dem,
        'year': median_yr
    })
    
    pred_data_low = pd.DataFrame({
        'modernity_index': mod_range,
        'v2x_libdem': low_dem,
        'year': median_yr
    })
    
    # Get predictions and confidence intervals
    pred_high = model.get_prediction(pred_data_high)
    pred_low = model.get_prediction(pred_data_low)
    
    pred_high_df = pred_high.summary_frame(alpha=0.05)
    pred_low_df = pred_low.summary_frame(alpha=0.05)
    
    # Setup figure
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Layer 1: Scatter plot of all data points (colored by democracy)
    scatter = ax.scatter(df['modernity_index'], df['tfr'],
                         c=df['v2x_libdem'], cmap='RdYlBu_r',  # Red (low dem) to Blue (high dem)
                         s=30, alpha=0.15, edgecolors='none', zorder=1)
    
    # Layer 2: Predicted regression lines
    ax.plot(mod_range, pred_high_df['mean'],
            linewidth=3, color='#3498DB', label=f'High Democracy (Dem = {high_dem:.2f})', 
            linestyle='-', zorder=3)
    
    ax.plot(mod_range, pred_low_df['mean'],
            linewidth=3, color='#E74C3C', label=f'Low Democracy (Dem = {low_dem:.2f})', 
            linestyle='--', zorder=3)
    
    # Layer 3: 95% Confidence Intervals (shaded)
    ax.fill_between(mod_range,
                    pred_high_df['mean_ci_lower'],
                    pred_high_df['mean_ci_upper'],
                    alpha=0.2, color='#3498DB', zorder=2)
    
    ax.fill_between(mod_range,
                    pred_low_df['mean_ci_lower'],
                    pred_low_df['mean_ci_upper'],
                    alpha=0.2, color='#E74C3C', zorder=2)
    
    # Add reference lines
    ax.axhline(y=2.1, color='green', linestyle='--', linewidth=2, alpha=0.9, label='Replacement (2.1)', zorder=4)
    
    # Add colorbar for scatter points
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Liberal Democracy Index', fontsize=12, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)
    
    # Calculate and annotate "Cushion Zone" (gap at high modernity)
    # Use the maximum modernity_index value
    max_mod_idx = np.argmax(mod_range)
    tfr_high_dem_max = pred_high_df['mean'].iloc[max_mod_idx]
    tfr_low_dem_max = pred_low_df['mean'].iloc[max_mod_idx]
    cushion_gap = tfr_low_dem_max - tfr_high_dem_max
    
    # Annotate the Cushion Zone
    max_mod = mod_range[max_mod_idx]
    mid_tfr = (tfr_high_dem_max + tfr_low_dem_max) / 2
    
    ax.annotate('Democratic Cushion\n(prevents collapse to 0.44)',
                xy=(max_mod, mid_tfr),
                xytext=(-230, -30),
                textcoords='offset points',
                fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8, edgecolor='black'),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                zorder=5)
    
    # Add interaction significance annotation (p-value from country-clustered SEs)
    ax.text(0.02, 0.98, f'Interaction {pval_str}\n(Country-Clustered SE)',
            transform=ax.transAxes, fontsize=12, fontweight='bold',
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8, edgecolor='black'),
            zorder=5)
    
    # Customize
    ax.set_xlabel('Modernity Index (PCA)', fontsize=15, fontweight='bold')
    ax.set_ylabel('Total Fertility Rate', fontsize=15, fontweight='bold')
    ax.set_title('Figure 4: The Cushion Effect (Empirical)\nDemocracy × Modernity Interaction (N=2,989)',
                 fontsize=18, fontweight='bold', pad=20)
    
    ax.tick_params(labelsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', framealpha=0.9, fontsize=12)
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "Figure_4_Interaction_Cushion_Empirical.png", dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"[OK] Figure 4 saved to {FIGS_DIR}/Figure_4_Interaction_Cushion_Empirical.png")
    
    # Print model summary
    print(f"\nInteraction Coefficient: {interaction_coef:.4f}")
    print(f"Interaction P-value: {interaction_pval:.6f} ({pval_str})")
    print(f"Cushion Gap (at max modernity): {cushion_gap:.4f}")
    
    plt.close()


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("FINAL FIGURE GENERATION")
    print("=" * 80)
    print("\nGenerating all 4 final figures using consistent sample (N=2,989)\n")
    
    # Load and filter data
    df = load_and_filter_data()
    
    print(f"\nFinal sample size: N={len(df):,}")
    
    # Generate all figures in manuscript order
    create_figure2_tfr_trends(df)  # Figure 1: The Hook
    create_figure1_scope_justification(df)  # Figure 2: The Methods Defense
    create_figure3_trilemma_scatter(df)  # Figure 3: The Results
    create_figure4_interaction_cushion(df)  # Figure 4: The Mechanism (Empirical)
    
    print("\n" + "=" * 80)
    print("ALL FIGURES GENERATED")
    print("=" * 80)
    print(f"\nAll figures regenerated with N={len(df):,}")
    print("\nFigures saved (in manuscript order):")
    print("  - figures/Figure_1_TFR_Trends.png (The Hook)")
    print("  - figures/Figure_2_Scope_Justification.png (The Methods Defense)")
    print("  - figures/Figure_3_Trilemma_Scatter.png (The Results)")
    print("  - figures/Figure_4_Interaction_Cushion_Empirical.png (The Mechanism - Empirical)")


if __name__ == "__main__":
    main()
