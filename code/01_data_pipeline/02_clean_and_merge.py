"""
02_clean_and_merge.py

This script:
1. Processes V-Dem dataset
2. Processes World Bank datasets (wide to long format)
3. Merges all datasets
4. Performs feature engineering and cleaning
5. Creates final analysis-ready dataset
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"

# Input files
VDEM_FILE = DATA_DIR / "V-Dem-CY-Full+Others-v15.csv"
WB_FILES = {
    "tfr": DATA_DIR / "wb_TFR.csv",
    "gdp_ppp": DATA_DIR / "wb_GDP_PPP.csv",
    "fem_edu": DATA_DIR / "wb_Education.csv",
    "urbanization": DATA_DIR / "wb_Urbanization.csv",
    "female_labor_force": DATA_DIR / "wb_female_labor_force.csv",
    "health_exp": DATA_DIR / "wb_Health_Exp.csv",
    "edu_exp": DATA_DIR / "wb_Edu_Exp.csv"
}

# Output file
OUTPUT_FILE = DATA_DIR / "final_regression_panel.csv"


def process_vdem():
    """Load and process V-Dem dataset."""
    print("=" * 60)
    print("Processing V-Dem Dataset")
    print("=" * 60)
    
    print(f"Loading {VDEM_FILE}...")
    df = pd.read_csv(VDEM_FILE, low_memory=False)
    
    print(f"Original shape: {df.shape[0]:,} rows Ã— {df.shape[1]} columns")
    
    # Rename country_text_id to iso3
    if 'country_text_id' in df.columns:
        df = df.rename(columns={'country_text_id': 'iso3'})
        print("[OK] Renamed 'country_text_id' to 'iso3'")
    
    # Filter to keep only required columns
    required_cols = ['iso3', 'country_name', 'year', 'v2x_libdem']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    df = df[required_cols].copy()
    print(f"[OK] Filtered to columns: {required_cols}")
    print(f"Final shape: {df.shape[0]:,} rows Ã— {df.shape[1]} columns")
    
    return df


def process_wb(filepath, value_name):
    """
    Process World Bank CSV from wide to long format.
    
    Parameters:
    -----------
    filepath : Path
        Path to the World Bank CSV file
    value_name : str
        Name for the value column (e.g., 'tfr', 'gdp_ppp')
    
    Returns:
    --------
    pd.DataFrame
        Long-format dataframe with columns: iso3, year, value_name
    """
    print(f"\nProcessing {filepath.name}...")
    
    df = pd.read_csv(filepath)
    print(f"Original shape: {df.shape[0]:,} rows Ã— {df.shape[1]} columns")
    
    # Rename Country Code to iso3
    if 'Country Code' in df.columns:
        df = df.rename(columns={'Country Code': 'iso3'})
        print("[OK] Renamed 'Country Code' to 'iso3'")
    elif 'Country Code' not in df.columns and 'iso3' not in df.columns:
        # Check for alternative column names
        if 'CountryCode' in df.columns:
            df = df.rename(columns={'CountryCode': 'iso3'})
        else:
            raise ValueError(f"Could not find 'Country Code' or 'iso3' column in {filepath}")
    
    # Identify year columns (numeric columns that represent years)
    # Year columns are typically named as years (e.g., '1960', '1961', etc.)
    id_vars = ['iso3']  # Keep iso3 as identifier
    
    # Find all columns that are numeric year columns
    year_cols = []
    for col in df.columns:
        if col not in id_vars:
            # Try to convert column name to int - if successful, it's a year column
            try:
                year_val = int(col)
                if 1950 <= year_val <= 2100:  # Reasonable year range
                    year_cols.append(col)
            except ValueError:
                pass
    
    if not year_cols:
        raise ValueError(f"No year columns found in {filepath}")
    
    print(f"[OK] Found {len(year_cols)} year columns ({min(year_cols)}-{max(year_cols)})")
    
    # Melt the dataframe
    df_long = pd.melt(
        df,
        id_vars=id_vars,
        value_vars=year_cols,
        var_name='year',
        value_name=value_name
    )
    
    # Convert year to integer
    df_long['year'] = df_long['year'].astype(int)
    
    # Drop rows where iso3 is null
    df_long = df_long.dropna(subset=['iso3'])
    
    print(f"[OK] Melted to long format")
    print(f"Final shape: {df_long.shape[0]:,} rows Ã— {df_long.shape[1]} columns")
    
    return df_long


def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("Data Cleaning and Merging")
    print("=" * 60 + "\n")
    
    # Task 1: Process V-Dem
    vdem_df = process_vdem()
    
    # Task 2: Process World Bank data
    print("\n" + "=" * 60)
    print("Processing World Bank Datasets")
    print("=" * 60)
    
    wb_dfs = {}
    for value_name, filepath in WB_FILES.items():
        if not filepath.exists():
            raise FileNotFoundError(f"World Bank file not found: {filepath}")
        wb_dfs[value_name] = process_wb(filepath, value_name)
    
    # Task 3: Merge datasets
    print("\n" + "=" * 60)
    print("Merging Datasets")
    print("=" * 60)
    
    # Start with V-Dem as base
    merged_df = vdem_df.copy()
    print(f"Starting with V-Dem: {merged_df.shape[0]:,} rows")
    
    # Left join with each WB dataset
    for value_name, wb_df in wb_dfs.items():
        before_rows = len(merged_df)
        merged_df = merged_df.merge(
            wb_df[['iso3', 'year', value_name]],
            on=['iso3', 'year'],
            how='left'
        )
        print(f"[OK] Merged {value_name}: {merged_df.shape[0]:,} rows "
              f"({merged_df[value_name].notna().sum():,} non-null values)")
    
    print(f"\nMerged dataset shape: {merged_df.shape[0]:,} rows Ã— {merged_df.shape[1]} columns")
    
    # Task 4: Feature Engineering & Cleaning
    print("\n" + "=" * 60)
    print("Feature Engineering & Cleaning")
    print("=" * 60)
    
    # Create log_gdp column (only for positive values)
    merged_df['log_gdp'] = np.where(
        (merged_df['gdp_ppp'].notna()) & (merged_df['gdp_ppp'] > 0),
        np.log(merged_df['gdp_ppp']),
        np.nan
    )
    print(f"[OK] Created log_gdp column")
    
    # Filter to years 1990-2024
    before_filter = len(merged_df)
    merged_df = merged_df[(merged_df['year'] >= 1990) & (merged_df['year'] <= 2024)].copy()
    print(f"[OK] Filtered to years 1990-2024: {before_filter:,} -> {len(merged_df):,} rows")
    
    # Drop rows where tfr is null
    before_drop = len(merged_df)
    merged_df = merged_df.dropna(subset=['tfr'])
    print(f"[OK] Dropped rows with null tfr: {before_drop:,} -> {len(merged_df):,} rows")
    
    # Save final dataset
    merged_df.to_csv(OUTPUT_FILE, index=False)
    print(f"[OK] Saved final dataset to {OUTPUT_FILE}")
    
    # Output summary
    print("\n" + "=" * 60)
    print("Final Dataset Summary")
    print("=" * 60)
    
    print(f"\nFinal shape: {merged_df.shape[0]:,} rows Ã— {merged_df.shape[1]} columns")
    print(f"\nFirst 5 rows:")
    print(merged_df.head().to_string())
    
    # Correlation matrix
    print("\n" + "=" * 60)
    print("Correlation Matrix")
    print("=" * 60)
    
    corr_vars = ['v2x_libdem', 'tfr', 'log_gdp', 'fem_edu']
    corr_df = merged_df[corr_vars].corr()
    
    print("\nCorrelation between key variables:")
    print(corr_df.to_string())
    
    # Additional summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    print(merged_df[corr_vars].describe().to_string())
    
    # Welfare spending variables coverage
    print("\n" + "=" * 60)
    print("Welfare Spending Variables Coverage")
    print("=" * 60)
    if 'health_exp' in merged_df.columns:
        health_exp_count = merged_df['health_exp'].notna().sum()
        health_exp_pct = (health_exp_count / len(merged_df)) * 100
        print(f"health_exp: {health_exp_count:,} non-null values ({health_exp_pct:.1f}% coverage)")
    else:
        print("health_exp: Column not found")
    
    if 'edu_exp' in merged_df.columns:
        edu_exp_count = merged_df['edu_exp'].notna().sum()
        edu_exp_pct = (edu_exp_count / len(merged_df)) * 100
        print(f"edu_exp: {edu_exp_count:,} non-null values ({edu_exp_pct:.1f}% coverage)")
    else:
        print("edu_exp: Column not found")
    
    print("\n[OK] Data cleaning and merging complete!")


if __name__ == "__main__":
    main()
