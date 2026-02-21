"""
19_infographic_sample_justification.py

Creates a three-panel academic infographic visualizing why restricting the sample
from N=5,905 to N=2,989 is theoretically justified. The figure demonstrates that
excluded observations represent a structurally distinct "pre-modern" population
unsuitable for testing the "Double Lock" theory.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"

OUTPUT_FILE = RESULTS_DIR / "infographic_sample_justification.png"


def load_data():
    """Load the final regression panel."""
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)
    
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")
    
    return df


def partition_data(df):
    """
    Partition data into complete cases (kept) and incomplete cases (dropped).
    """
    print("\n" + "=" * 80)
    print("Partitioning Data")
    print("=" * 80)
    
    # Define variables of interest
    model_vars = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
    
    print(f"\nModel variables: {model_vars}")
    
    # Create boolean mask for complete cases
    mask_complete = df[model_vars].notna().all(axis=1)
    
    # Create dataframes
    df_kept = df[mask_complete].copy()
    df_dropped = df[~mask_complete].copy()
    
    # Add status column
    df_kept['Status'] = 'Final Sample (Modern)'
    df_dropped['Status'] = 'Excluded (Pre-Modern/Missing Data)'
    
    print(f"\nComplete cases (kept): {len(df_kept):,}")
    print(f"Incomplete cases (dropped): {len(df_dropped):,}")
    print(f"Total: {len(df):,}")
    
    # Combine for plotting
    df_plot = pd.concat([df_kept, df_dropped], ignore_index=True)
    
    return df_kept, df_dropped, df_plot, model_vars


def plot_panel1_missing_data(ax, df_dropped, model_vars):
    """
    Panel 1: Bar chart showing missing values per variable.
    Highlights fem_edu as the primary constraint.
    """
    print("\nCreating Panel 1: Missing Data Analysis")
    
    # Calculate missing counts for each variable in dropped data
    missing_counts = df_dropped[model_vars].isna().sum().sort_values(ascending=True)
    
    # Create color list - highlight fem_edu in red
    colors = ['#3498DB' if var != 'fem_edu' else '#E74C3C' for var in missing_counts.index]
    
    # Create horizontal bar chart
    bars = ax.barh(range(len(missing_counts)), missing_counts.values, color=colors, alpha=0.8)
    
    # Customize
    ax.set_yticks(range(len(missing_counts)))
    ax.set_yticklabels(missing_counts.index, fontsize=10)
    ax.set_xlabel('Number of Missing Observations', fontsize=11, fontweight='bold')
    ax.set_title('A. Primary Reason for Exclusion: Missing Education Data', 
                 fontsize=12, fontweight='bold', pad=15)
    
    # Add value labels on bars
    for i, (idx, val) in enumerate(missing_counts.items()):
        ax.text(val + 50, i, f'{int(val):,}', va='center', fontsize=9, fontweight='bold')
    
    # Add grid
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Add annotation for fem_edu
    fem_edu_idx = list(missing_counts.index).index('fem_edu')
    fem_edu_val = missing_counts['fem_edu']
    ax.annotate('Primary Constraint',
                xy=(fem_edu_val, fem_edu_idx),
                xytext=(fem_edu_val + 200, fem_edu_idx - 0.3),
                fontsize=9, fontweight='bold', color='#E74C3C',
                arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=1.5))


def plot_panel2_structural_divergence(ax, df_kept, df_dropped):
    """
    Panel 2: Boxplot comparing standardized variables between groups.
    Shows structural differences in GDP, democracy, and time period.
    """
    print("\nCreating Panel 2: Structural Divergence")
    
    # Variables to compare (standardize these)
    compare_vars = ['log_gdp', 'v2x_libdem', 'year']
    
    # Standardize variables across entire dataset for fair comparison
    df_combined = pd.concat([df_kept[compare_vars + ['Status']], 
                             df_dropped[compare_vars + ['Status']]], ignore_index=True)
    
    # Standardize
    for var in compare_vars:
        mean_val = df_combined[var].mean()
        std_val = df_combined[var].std()
        df_kept[f'{var}_z'] = (df_kept[var] - mean_val) / std_val
        df_dropped[f'{var}_z'] = (df_dropped[var] - mean_val) / std_val
    
    # Prepare data for plotting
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
    
    # Create boxplot
    sns.boxplot(data=df_plot, x='Variable', y='Z-Score', hue='Status', ax=ax,
                palette=['#3498DB', '#E74C3C'], width=0.6)
    
    # Customize
    ax.set_title('B. Structural Differences (Standardized)', 
                 fontsize=12, fontweight='bold', pad=15)
    ax.set_ylabel('Z-Score (Deviation from Global Mean)', fontsize=11, fontweight='bold')
    ax.set_xlabel('')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Labels are already set correctly by seaborn
    
    # Move legend
    ax.legend(title='', loc='upper right', framealpha=0.9, fontsize=9)


def plot_panel3_demographic_divide(ax, df_kept, df_dropped):
    """
    Panel 3: KDE plot comparing TFR distributions between groups.
    Shows distinct fertility regimes.
    """
    print("\nCreating Panel 3: Demographic Divide")
    
    # Create KDE plots
    sns.kdeplot(data=df_kept, x='tfr', label='Final Sample (Modern)', 
                fill=True, alpha=0.6, color='#3498DB', ax=ax, linewidth=2)
    sns.kdeplot(data=df_dropped, x='tfr', label='Excluded (Pre-Modern/Missing Data)', 
                fill=True, alpha=0.6, color='#E74C3C', ax=ax, linewidth=2)
    
    # Add vertical lines for key thresholds
    ax.axvline(x=2.1, color='green', linestyle='--', linewidth=2, alpha=0.7, 
               label='Replacement Level (2.1)')
    ax.axvline(x=1.6, color='orange', linestyle='--', linewidth=2, alpha=0.7, 
               label='Structural Ceiling (1.6)')
    
    # Customize
    ax.set_title('C. Distinct Fertility Regimes', 
                 fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Total Fertility Rate (TFR)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
    
    # Add text annotations
    ax.text(2.1, ax.get_ylim()[1] * 0.9, 'Replacement', 
            rotation=90, va='top', ha='right', fontsize=8, color='green', fontweight='bold')
    ax.text(1.6, ax.get_ylim()[1] * 0.9, 'Ceiling', 
            rotation=90, va='top', ha='right', fontsize=8, color='orange', fontweight='bold')


def create_infographic():
    """Create the three-panel infographic."""
    print("\n" + "=" * 80)
    print("Creating Infographic")
    print("=" * 80)
    
    # Load data
    df = load_data()
    
    # Partition data
    df_kept, df_dropped, df_plot, model_vars = partition_data(df)
    
    # Setup figure
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('white')
    
    # Create panels
    plot_panel1_missing_data(axes[0], df_dropped, model_vars)
    plot_panel2_structural_divergence(axes[1], df_kept, df_dropped)
    plot_panel3_demographic_divide(axes[2], df_kept, df_dropped)
    
    # Add global suptitle
    fig.suptitle('Justifying the Scope Condition: Excluding Pre-Modern Contexts Improves Theoretical Validity',
                 fontsize=14, fontweight='bold', y=1.02)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    # Save figure
    plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"\n[OK] Infographic saved to {OUTPUT_FILE}")
    
    plt.close()
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    print("\nFinal Sample (Modern) - Mean Values:")
    print(f"  TFR: {df_kept['tfr'].mean():.2f}")
    print(f"  Democracy: {df_kept['v2x_libdem'].mean():.3f}")
    print(f"  Log GDP: {df_kept['log_gdp'].mean():.2f}")
    print(f"  Year: {df_kept['year'].mean():.0f}")
    
    print("\nExcluded (Pre-Modern/Missing Data) - Mean Values:")
    print(f"  TFR: {df_dropped['tfr'].mean():.2f}")
    print(f"  Democracy: {df_dropped['v2x_libdem'].mean():.3f}")
    print(f"  Log GDP: {df_dropped['log_gdp'].mean():.2f}")
    print(f"  Year: {df_dropped['year'].mean():.0f}")


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("SAMPLE JUSTIFICATION INFOGRAPHIC")
    print("=" * 80)
    print("\nCreating three-panel infographic to justify sample restriction")
    print("from N=5,905 to N=2,989\n")
    
    create_infographic()
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nInfographic saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
