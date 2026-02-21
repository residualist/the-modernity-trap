"""
21_create_descriptive_table.py

Generates Table 1: Descriptive Statistics for the manuscript using the EXACT same
N=2,989 sample as the final figures and regressions.

This script:
1. Loads and filters data using the same listwise deletion as other scripts
2. Calculates descriptive statistics (Mean, SD, Min, Max) for key variables
3. Formats output as a Markdown table
4. Prints to console for easy copy-paste
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "final_regression_panel.csv"


def load_and_filter_data():
    """
    Load data and apply listwise deletion to get the exact same sample as regression table.
    Matches filtering logic from 18_final_table_generation.py and 20_final_figure_generation.py
    """
    print("=" * 80)
    print("Loading and Filtering Data")
    print("=" * 80)
    
    # Load data
    df = pd.read_csv(INPUT_FILE)
    print(f"Initial observations: {len(df):,}")
    
    # Define model variables (must match other scripts exactly)
    model_vars = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
    
    print(f"\nModel variables: {model_vars}")
    
    # Apply listwise deletion (drop rows missing ANY of these variables)
    # Include country_name for full names in output
    df_filtered = df[model_vars + ['iso3', 'year', 'gdp_ppp', 'country_name']].dropna()
    
    print(f"\nAfter listwise deletion: {len(df_filtered):,} observations")
    print(f"Expected: ~2,989")
    
    # Assert N is roughly correct
    assert 2980 <= len(df_filtered) <= 3000, f"Unexpected sample size: {len(df_filtered)}"
    
    print(f"Unique countries: {df_filtered['iso3'].nunique()}")
    print(f"Year range: {df_filtered['year'].min()} - {df_filtered['year'].max()}")
    
    return df_filtered


def calculate_descriptive_stats(df):
    """
    Calculate descriptive statistics for Table 1.
    Returns a dictionary with formatted statistics.
    """
    print("\n" + "=" * 80)
    print("Calculating Descriptive Statistics")
    print("=" * 80)
    
    stats = {}
    
    # 1. Total Fertility Rate
    stats['tfr'] = {
        'name': 'Total Fertility Rate',
        'mean': df['tfr'].mean(),
        'sd': df['tfr'].std(),
        'min': df['tfr'].min(),
        'max': df['tfr'].max(),
        'n': len(df)
    }
    
    # 2. Liberal Democracy Index
    stats['v2x_libdem'] = {
        'name': 'Liberal Democracy Index (0-1)',
        'mean': df['v2x_libdem'].mean(),
        'sd': df['v2x_libdem'].std(),
        'min': df['v2x_libdem'].min(),
        'max': df['v2x_libdem'].max(),
        'n': len(df)
    }
    
    # 3. Log GDP per Capita
    stats['log_gdp'] = {
        'name': 'Log GDP per Capita',
        'mean': df['log_gdp'].mean(),
        'sd': df['log_gdp'].std(),
        'min': df['log_gdp'].min(),
        'max': df['log_gdp'].max(),
        'n': len(df)
    }
    
    # 4. GDP per Capita (in thousands) - convert from log or use raw column
    if 'gdp_ppp' in df.columns:
        gdp_thousands = df['gdp_ppp'] / 1000  # Convert to thousands
    else:
        # Convert from log_gdp if raw column not available
        gdp_thousands = np.exp(df['log_gdp']) / 1000
    
    stats['gdp_thousands'] = {
        'name': 'GDP per Capita ($1000s, PPP)',
        'mean': gdp_thousands.mean(),
        'sd': gdp_thousands.std(),
        'min': gdp_thousands.min(),
        'max': gdp_thousands.max(),
        'n': len(df)
    }
    
    # 5. Female Tertiary Enrollment
    stats['fem_edu'] = {
        'name': 'Female Tertiary Enrollment (%)',
        'mean': df['fem_edu'].mean(),
        'sd': df['fem_edu'].std(),
        'min': df['fem_edu'].min(),
        'max': df['fem_edu'].max(),
        'n': len(df)
    }
    
    # 6. Female Labor Force Participation
    stats['female_labor_force'] = {
        'name': 'Female Labor Force Participation (%)',
        'mean': df['female_labor_force'].mean(),
        'sd': df['female_labor_force'].std(),
        'min': df['female_labor_force'].min(),
        'max': df['female_labor_force'].max(),
        'n': len(df)
    }
    
    # 7. Urbanization Rate
    stats['urbanization'] = {
        'name': 'Urbanization Rate (%)',
        'mean': df['urbanization'].mean(),
        'sd': df['urbanization'].std(),
        'min': df['urbanization'].min(),
        'max': df['urbanization'].max(),
        'n': len(df)
    }
    
    return stats


def get_example_values(df, stats):
    """
    Get example observations (country-year) that correspond to min/max values,
    and also find observations closest to mean, mean-SD, and mean+SD.
    Returns a dictionary with examples for each variable.
    """
    examples = {}
    
    # Helper to get country-year for min/max
    def get_example(var_name, is_max=False):
        if var_name == 'gdp_thousands':
            if 'gdp_ppp' in df.columns:
                values = df['gdp_ppp'] / 1000
            else:
                values = np.exp(df['log_gdp']) / 1000
            target_val = values.max() if is_max else values.min()
            idx = values.idxmax() if is_max else values.idxmin()
        else:
            target_val = df[var_name].max() if is_max else df[var_name].min()
            idx = df[var_name].idxmax() if is_max else df[var_name].idxmin()
        
        row = df.loc[idx]
        country_name = row.get('country_name', row['iso3']) if 'country_name' in row else row['iso3']
        return {
            'value': target_val,
            'country': country_name,
            'iso3': row['iso3'],
            'year': int(row['year'])
        }
    
    # Helper to find observation closest to a target value
    def find_closest(var_name, target_value, min_value=None):
        if var_name == 'gdp_thousands':
            if 'gdp_ppp' in df.columns:
                values = df['gdp_ppp'] / 1000
            else:
                values = np.exp(df['log_gdp']) / 1000
        else:
            values = df[var_name]
        
        # If min_value is specified and target is below it, use min_value instead
        if min_value is not None and target_value < min_value:
            target_value = min_value
        
        # Find index with minimum absolute difference
        idx = (values - target_value).abs().idxmin()
        row = df.loc[idx]
        country_name = row.get('country_name', row['iso3']) if 'country_name' in row else row['iso3']
        return {
            'value': values.loc[idx],
            'country': country_name,
            'iso3': row['iso3'],
            'year': int(row['year'])
        }
    
    # Get examples for each variable (min, max, mean, mean-SD, mean+SD)
    var_keys = ['tfr', 'v2x_libdem', 'log_gdp', 'gdp_thousands', 'fem_edu', 
                'female_labor_force', 'urbanization']
    
    for var_key in var_keys:
        stat = stats[var_key]
        mean_val = stat['mean']
        sd_val = stat['sd']
        min_val = stat['min']
        
        # For mean_minus_sd, ensure we don't go below the actual minimum
        mean_minus_sd_target = max(mean_val - sd_val, min_val)
        
        examples[var_key] = {
            'min': get_example(var_key, is_max=False),
            'max': get_example(var_key, is_max=True),
            'mean': find_closest(var_key, mean_val),
            'mean_minus_sd': find_closest(var_key, mean_minus_sd_target, min_value=min_val),
            'mean_plus_sd': find_closest(var_key, mean_val + sd_val)
        }
    
    return examples


def format_table(stats, examples):
    """
    Format descriptive statistics as a Markdown table with example values.
    """
    print("\n" + "=" * 80)
    print("Generating Table 1: Descriptive Statistics")
    print("=" * 80)
    
    table_lines = []
    table_lines.append("# Table 1: Descriptive Statistics")
    table_lines.append("")
    table_lines.append(f"Sample: N = {stats['tfr']['n']:,} country-year observations")
    table_lines.append("")
    table_lines.append("| Variable | Mean | SD | Min | Max | N |")
    table_lines.append("|----------|------|----|----|----|----|")
    
    # Order of variables (matching typical table structure)
    var_order = ['tfr', 'v2x_libdem', 'log_gdp', 'gdp_thousands', 'fem_edu', 
                 'female_labor_force', 'urbanization']
    
    for var_key in var_order:
        if var_key in stats:
            s = stats[var_key]
            table_lines.append(
                f"| {s['name']} | "
                f"{s['mean']:.2f} | "
                f"{s['sd']:.2f} | "
                f"{s['min']:.2f} | "
                f"{s['max']:.2f} | "
                f"{s['n']:,} |"
            )
    
    table_lines.append("")
    table_lines.append("**Note:** All statistics calculated on the final regression sample (N=2,989).")
    table_lines.append("GDP per Capita in thousands of 2017 international dollars (PPP).")
    table_lines.append("Female Tertiary Enrollment is gross enrollment ratio (can exceed 100%).")
    table_lines.append("")
    table_lines.append("---")
    table_lines.append("")
    table_lines.append("## Example Values (Min/Max Observations)")
    table_lines.append("")
    
    # Add example values for each variable
    var_names_map = {
        'tfr': 'Total Fertility Rate',
        'v2x_libdem': 'Liberal Democracy Index',
        'log_gdp': 'Log GDP per Capita',
        'gdp_thousands': 'GDP per Capita ($1000s)',
        'fem_edu': 'Female Tertiary Enrollment (%)',
        'female_labor_force': 'Female Labor Force Participation (%)',
        'urbanization': 'Urbanization Rate (%)'
    }
    
    for var_key in var_order:
        if var_key in examples:
            var_name = var_names_map.get(var_key, var_key)
            ex = examples[var_key]
            stat = stats[var_key]
            
            table_lines.append(f"### {var_name}")
            table_lines.append("")
            table_lines.append(f"**Minimum:** {ex['min']['value']:.2f} - {ex['min']['country']} ({ex['min']['year']})")
            table_lines.append(f"**Maximum:** {ex['max']['value']:.2f} - {ex['max']['country']} ({ex['max']['year']})")
            table_lines.append(f"**Mean:** {stat['mean']:.2f} - {ex['mean']['country']} ({ex['mean']['year']}, value: {ex['mean']['value']:.2f})")
            
            # Handle mean - SD (may be constrained to minimum)
            mean_minus_sd_target = max(stat['mean'] - stat['sd'], stat['min'])
            if mean_minus_sd_target == stat['min']:
                table_lines.append(f"**Mean - SD ({stat['mean'] - stat['sd']:.2f}, constrained to min):** {ex['mean_minus_sd']['country']} ({ex['mean_minus_sd']['year']}, value: {ex['mean_minus_sd']['value']:.2f})")
            else:
                table_lines.append(f"**Mean - SD ({mean_minus_sd_target:.2f}):** {ex['mean_minus_sd']['country']} ({ex['mean_minus_sd']['year']}, value: {ex['mean_minus_sd']['value']:.2f})")
            
            table_lines.append(f"**Mean + SD ({stat['mean'] + stat['sd']:.2f}):** {ex['mean_plus_sd']['country']} ({ex['mean_plus_sd']['year']}, value: {ex['mean_plus_sd']['value']:.2f})")
            table_lines.append("")
    
    return "\n".join(table_lines)


def print_table(table_content):
    """Print table to console for easy copy-paste."""
    print("\n" + "=" * 80)
    print("TABLE 1: DESCRIPTIVE STATISTICS")
    print("=" * 80)
    print("\n" + table_content)
    print("\n" + "=" * 80)
    print("Copy the table above for your manuscript.")
    print("=" * 80)


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("DESCRIPTIVE STATISTICS TABLE GENERATION")
    print("=" * 80)
    print("\nGenerating Table 1 using consistent sample (N=2,989)\n")
    
    # Load and filter data
    df = load_and_filter_data()
    
    # Calculate descriptive statistics
    stats = calculate_descriptive_stats(df)
    
    # Get example values (min/max observations)
    examples = get_example_values(df, stats)
    
    # Format table
    table_content = format_table(stats, examples)
    
    # Print to console
    print_table(table_content)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nTable generated for N={len(df):,} observations")


if __name__ == "__main__":
    main()
