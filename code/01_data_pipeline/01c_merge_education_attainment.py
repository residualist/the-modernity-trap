"""
01c_merge_education_attainment.py

This script merges education attainment data with final_regression_panel.csv
and ensures we maintain N = 2989 observations (the same as the original panel).

The goal is to add education attainment variables while preserving the same sample.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_PANEL = DATA_DIR / "final_regression_panel.csv"
OUTPUT_PANEL = DATA_DIR / "final_regression_panel_with_attainment.csv"
# IMPORTANT: We do NOT modify the original final_regression_panel.csv
# All changes are saved to a separate file: final_regression_panel_with_attainment.csv

# Expected N for Model 3 (complete cases)
EXPECTED_N_OBS = 2989
EXPECTED_N_CLUSTERS = 161

# Education attainment files (downloaded by 01b_acquire_education_attainment.py)
EDUCATION_ATTAINMENT_FILES = {
    "Edu_Attain_Upper_Sec_FE": DATA_DIR / "wb_Edu_Attain_Upper_Sec_FE.csv",
    "Edu_Attain_Post_Sec_FE": DATA_DIR / "wb_Edu_Attain_Post_Sec_FE.csv",
    "Edu_Attain_Short_Cycle_Tertiary_FE": DATA_DIR / "wb_Edu_Attain_Short_Cycle_Tertiary_FE.csv",
    "Edu_Attain_Bachelors_FE": DATA_DIR / "wb_Edu_Attain_Bachelors_FE.csv",
    "Edu_Attain_Masters_FE": DATA_DIR / "wb_Edu_Attain_Masters_FE.csv"
}

# Variable name mappings (World Bank column names → our variable names)
VARIABLE_NAMES = {
    "Edu_Attain_Upper_Sec_FE": "fem_edu_attain_upper_sec",
    "Edu_Attain_Post_Sec_FE": "fem_edu_attain_post_sec",
    "Edu_Attain_Short_Cycle_Tertiary_FE": "fem_edu_attain_short_tertiary",
    "Edu_Attain_Bachelors_FE": "fem_edu_attain_bachelors",
    "Edu_Attain_Masters_FE": "fem_edu_attain_masters"
}


def load_education_attainment_data():
    """Load all education attainment datasets."""
    print("=" * 80)
    print("Loading Education Attainment Data")
    print("=" * 80)
    
    attainment_data = {}
    
    for name, file_path in EDUCATION_ATTAINMENT_FILES.items():
        if not file_path.exists():
            print(f"\n[WARNING] File not found: {file_path}")
            print(f"  Skipping {name}")
            continue
        
        print(f"\nLoading {name}...")
        try:
            df = pd.read_csv(file_path)
            print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
            print(f"  Columns: {', '.join(df.columns[:5].tolist())}...")
            
            # Check for required columns
            if 'Country Code' not in df.columns:
                print(f"  [WARNING] 'Country Code' column not found. Available: {df.columns.tolist()}")
                continue
            
            attainment_data[name] = df
            print(f"  [OK] Loaded successfully")
        except Exception as e:
            print(f"  [ERROR] Failed to load {name}: {e}")
            continue
    
    return attainment_data


def reshape_wb_data(df, var_name):
    """
    Reshape World Bank data from wide to long format.
    
    World Bank data comes in wide format:
    Country Code | Country Name | 1990 | 1991 | 1992 | ...
    
    We need long format:
    iso3 | year | var_name
    """
    # Find the country code column (could be 'Country Code' or 'CountryCode')
    country_code_col = None
    for col in df.columns:
        if 'Country Code' in col or col == 'CountryCode':
            country_code_col = col
            break
    
    if country_code_col is None:
        raise ValueError(f"Could not find country code column in {df.columns.tolist()}")
    
    # Get year columns (all columns except country code and name)
    country_name_col = None
    for col in df.columns:
        if 'Country Name' in col or col == 'CountryName':
            country_name_col = col
            break
    
    # Year columns are all numeric columns (or columns that can be converted to years)
    year_cols = []
    for col in df.columns:
        if col in [country_code_col, country_name_col]:
            continue
        # Try to convert to numeric (years)
        try:
            year_val = pd.to_numeric(col, errors='coerce')
            if not pd.isna(year_val) and 1900 <= year_val <= 2100:
                year_cols.append(col)
        except:
            continue
    
    if not year_cols:
        raise ValueError(f"Could not find year columns in {df.columns.tolist()}")
    
    print(f"  Found {len(year_cols)} year columns (range: {min(year_cols)} - {max(year_cols)})")
    
    # Reshape to long format
    id_vars = [country_code_col]
    if country_name_col:
        id_vars.append(country_name_col)
    
    df_long = pd.melt(
        df,
        id_vars=id_vars,
        value_vars=year_cols,
        var_name='year',
        value_name=var_name
    )
    
    # Convert year to integer
    df_long['year'] = pd.to_numeric(df_long['year'], errors='coerce')
    
    # Rename country code column
    df_long = df_long.rename(columns={country_code_col: 'iso3'})
    
    # Drop rows with missing values
    df_long = df_long.dropna(subset=['iso3', 'year', var_name])
    
    # Convert value to numeric
    df_long[var_name] = pd.to_numeric(df_long[var_name], errors='coerce')
    df_long = df_long.dropna(subset=[var_name])
    
    return df_long[['iso3', 'year', var_name]]


def merge_attainment_with_panel(panel_df, attainment_data):
    """Merge education attainment data with the panel."""
    print("\n" + "=" * 80)
    print("Merging Education Attainment Data")
    print("=" * 80)
    
    merged_df = panel_df.copy()
    print(f"\nStarting with panel: {len(merged_df):,} observations")
    print(f"  Countries: {merged_df['iso3'].nunique()}")
    print(f"  Year range: {merged_df['year'].min()} - {merged_df['year'].max()}")
    
    # Merge each attainment variable
    for name, df_raw in attainment_data.items():
        var_name = VARIABLE_NAMES[name]
        print(f"\nProcessing {name} -> {var_name}...")
        
        try:
            # Reshape World Bank data
            df_long = reshape_wb_data(df_raw, var_name)
            print(f"  Reshaped to long format: {len(df_long):,} observations")
            print(f"  Countries: {df_long['iso3'].nunique()}")
            print(f"  Year range: {df_long['year'].min()} - {df_long['year'].max()}")
            
            # Merge with panel
            before_merge = len(merged_df)
            merged_df = merged_df.merge(
                df_long,
                on=['iso3', 'year'],
                how='left'
            )
            after_merge = len(merged_df)
            
            # Count non-missing values
            non_missing = merged_df[var_name].notna().sum()
            print(f"  Merged: {before_merge:,} -> {after_merge:,} observations")
            print(f"  Non-missing values: {non_missing:,} ({100*non_missing/len(merged_df):.1f}%)")
            
        except Exception as e:
            print(f"  [ERROR] Failed to merge {name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    return merged_df


def check_sample_size(merged_df):
    """Check if we can maintain N = 2989 with the new variables."""
    print("\n" + "=" * 80)
    print("Checking Sample Size")
    print("=" * 80)
    
    # Required variables for Model 3
    required_vars = [
        'tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 
        'fem_edu', 'female_labor_force'
    ]
    
    # Add new attainment variables
    attainment_vars = list(VARIABLE_NAMES.values())
    all_required = required_vars + attainment_vars
    
    print(f"\nRequired variables: {required_vars}")
    print(f"New attainment variables: {attainment_vars}")
    
    # Check complete cases for original Model 3
    # IMPORTANT: Keep 'iso3' and 'year' for counting countries
    print(f"\nOriginal Model 3 (without attainment):")
    check_vars = required_vars + ['iso3', 'year']
    df_original = merged_df[check_vars].dropna(subset=required_vars)
    print(f"  Complete cases: {len(df_original):,}")
    print(f"  Countries: {df_original['iso3'].nunique()}")
    
    if len(df_original) == EXPECTED_N_OBS:
        print(f"  [OK] Matches expected N = {EXPECTED_N_OBS}")
    else:
        print(f"  [WARNING] Expected N = {EXPECTED_N_OBS}, got {len(df_original):,}")
    
    # Check complete cases with attainment variables
    print(f"\nWith education attainment variables:")
    for var in attainment_vars:
        if var not in merged_df.columns:
            print(f"  {var}: [NOT FOUND]")
            continue
        
        check_vars_with_attain = required_vars + [var] + ['iso3', 'year']
        df_with_var = merged_df[check_vars_with_attain].dropna(subset=required_vars + [var])
        print(f"  {var}: N = {len(df_with_var):,} ({df_with_var['iso3'].nunique()} countries)")
    
    # Check all attainment variables together
    available_attainment_vars = [v for v in attainment_vars if v in merged_df.columns]
    if available_attainment_vars:
        check_vars_all = required_vars + available_attainment_vars + ['iso3', 'year']
        df_all_attainment = merged_df[check_vars_all].dropna(subset=required_vars + available_attainment_vars)
        print(f"\n  All attainment variables: N = {len(df_all_attainment):,} ({df_all_attainment['iso3'].nunique()} countries)")
    
    return df_original


def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("Merging Education Attainment Data with Final Regression Panel")
    print("=" * 80)
    print("\nGoal: Add education attainment variables while maintaining N = 2989\n")
    
    # Load main panel
    if not INPUT_PANEL.exists():
        raise FileNotFoundError(f"Panel file not found: {INPUT_PANEL}")
    
    print(f"Loading panel from {INPUT_PANEL}...")
    panel_df = pd.read_csv(INPUT_PANEL)
    print(f"Loaded {len(panel_df):,} observations × {panel_df.shape[1]} columns")
    
    # Load education attainment data
    attainment_data = load_education_attainment_data()
    
    if not attainment_data:
        print("\n[ERROR] No education attainment data found!")
        print("Please run 01b_acquire_education_attainment.py first.")
        return
    
    # Merge
    merged_df = merge_attainment_with_panel(panel_df, attainment_data)
    
    # Check sample size
    df_original = check_sample_size(merged_df)
    
    # Save merged panel
    print("\n" + "=" * 80)
    print("Saving Merged Panel")
    print("=" * 80)
    
    merged_df.to_csv(OUTPUT_PANEL, index=False)
    print(f"\n[OK] Saved merged panel to {OUTPUT_PANEL}")
    print(f"  Final shape: {merged_df.shape[0]:,} rows × {merged_df.shape[1]} columns")
    print(f"  Original Model 3 N: {len(df_original):,} (expected: {EXPECTED_N_OBS})")
    
    # Summary of new variables
    new_vars = [v for v in VARIABLE_NAMES.values() if v in merged_df.columns]
    if new_vars:
        print(f"\nNew variables added: {len(new_vars)}")
        for var in new_vars:
            non_missing = merged_df[var].notna().sum()
            print(f"  {var}: {non_missing:,} non-missing values ({100*non_missing/len(merged_df):.1f}%)")


if __name__ == "__main__":
    main()
