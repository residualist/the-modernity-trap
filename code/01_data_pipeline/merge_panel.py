#!/usr/bin/env python3
"""
merge_panel.py

This script:
1. Loads the two WIC raw CSVs and the main regression panel
2. Standardizes country names to ISO3 codes using manual mappings and pycountry
3. Calculates the weighted "Modernity" education variable (wic_fem_edu_20_39)
4. Merges WIC data onto the main panel
5. Applies linear interpolation to fill 5-year gaps in WIC data
6. Creates final variables (tfr_final, fem_edu_final) with fallback logic
7. Saves the updated panel as final_regression_panel_v3.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pycountry

# Configuration (release: paths relative to release root)
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
RESULTS_DIR = _RELEASE_ROOT / "results"

# Manual country name mappings for common mismatches
# These are checked BEFORE pycountry to ensure correct mappings
MANUAL_COUNTRY_MAPPINGS = {
    # Core mappings from user requirements
    "Iran (Islamic Republic of)": "IRN",
    "Turkey": "TUR",
    "Venezuela (Bolivarian Republic of)": "VEN",
    "Taiwan Province of China": "TWN",
    "Bolivia (Plurinational State of)": "BOL",
    "Democratic Republic of the Congo": "COD",
    "Tanzania": "TZA",
    "Syrian Arab Republic": "SYR",
    "Viet Nam": "VNM",
    "Russia": "RUS",
    "Republic of Moldova": "MDA",
    "South Korea": "KOR",
    "Republic of Korea": "KOR",
    "North Korea": "PRK",
    "Democratic People's Republic of Korea": "PRK",
    "Palestinian Territory": "PSE",
    "Occupied Palestinian Territory": "PSE",
    "Cape Verde": "CPV",
    # Additional common variations
    "United States": "USA",
    "United States of America": "USA",
    "United Kingdom": "GBR",
    "UK": "GBR",
    "Russian Federation": "RUS",
    "Korea": "KOR",
    "Iran": "IRN",
    "Iran, Islamic Republic of": "IRN",
    "Venezuela": "VEN",
    "Venezuela, Bolivarian Republic of": "VEN",
    "Syria": "SYR",
    "Libya": "LBY",
    "Libyan Arab Jamahiriya": "LBY",
    "Laos": "LAO",
    "Lao People's Democratic Republic": "LAO",
    "Palestine": "PSE",
    "Moldova": "MDA",
    "Macedonia": "MKD",
    "North Macedonia": "MKD",
    "Czech Republic": "CZE",
    "Czechia": "CZE",
    "United Republic of Tanzania": "TZA",
    "Myanmar": "MMR",
    "Burma": "MMR",
    "Bolivia": "BOL",
    "Vietnam": "VNM",
    "Taiwan": "TWN",
    "Congo, Democratic Republic of": "COD",
    "Swaziland": "SWZ",
    "Eswatini": "SWZ",
    "Micronesia (Federated States of)": "FSM",
    "Micronesia": "FSM",
    # Regional aggregates (these won't match individual countries, but keep for reference)
    "Central Asia": None,
    "Southern Asia": None,
    "Eastern Asia": None,
    "Western Asia": None,
    "Northern Africa": None,
    "Sub-Saharan Africa": None,
    "Latin America and the Caribbean": None,
    "Northern America": None,
    "Oceania": None,
    "Europe": None,
}

# Input files
WIC_EDUCATION_FILE = RESULTS_DIR / "wic_education_raw.csv"
WIC_TFR_FILE = RESULTS_DIR / "wic_tfr_raw.csv"

# Main panel: prefer data/ (release layout)
MAIN_PANEL_FILE = DATA_DIR / "final_regression_panel.csv"
if not MAIN_PANEL_FILE.exists():
    MAIN_PANEL_FILE = RESULTS_DIR / "final_regression_panel.csv"

# Output file
OUTPUT_FILE = RESULTS_DIR / "final_regression_panel_v3.csv"


def country_name_to_iso3(country_name):
    """
    Convert country name to ISO3 code.
    Checks manual mappings FIRST, then falls back to pycountry.
    Returns None if not found.
    """
    if pd.isna(country_name):
        return None
    
    # Check manual mappings FIRST (before pycountry)
    if country_name in MANUAL_COUNTRY_MAPPINGS:
        return MANUAL_COUNTRY_MAPPINGS[country_name]
    
    # Try direct lookup with pycountry
    try:
        country = pycountry.countries.lookup(country_name)
        return country.alpha_3
    except LookupError:
        pass
    
    # Try fuzzy matching with common name
    try:
        country = pycountry.countries.search_fuzzy(str(country_name))
        if country:
            return country[0].alpha_3
    except LookupError:
        pass
    
    return None


def standardize_countries(df, country_col):
    """
    Standardize country names in a dataframe to ISO3 codes.
    Adds a new column 'iso3' with the standardized codes.
    """
    print(f"Standardizing countries in column '{country_col}'...")
    
    # Get unique country names
    unique_countries = df[country_col].unique()
    print(f"Found {len(unique_countries)} unique country names")
    
    # Create mapping
    country_mapping = {}
    failed_mappings = []
    
    for country in unique_countries:
        # Check manual mappings first
        if country in MANUAL_COUNTRY_MAPPINGS:
            iso3 = MANUAL_COUNTRY_MAPPINGS[country]
            if iso3:  # Only add if not None (None means skip regional aggregates)
                country_mapping[country] = iso3
            else:
                failed_mappings.append(country)
        else:
            iso3 = country_name_to_iso3(country)
            if iso3:
                country_mapping[country] = iso3
            else:
                failed_mappings.append(country)
    
    if failed_mappings:
        print(f"WARNING: Could not map {len(failed_mappings)} countries:")
        for country in failed_mappings[:10]:  # Show first 10
            print(f"  - {country}")
        if len(failed_mappings) > 10:
            print(f"  ... and {len(failed_mappings) - 10} more")
    
    # Apply mapping
    df['iso3'] = df[country_col].map(country_mapping)
    
    # Report success rate
    mapped_count = df['iso3'].notna().sum()
    total_count = len(df)
    print(f"Mapped {mapped_count}/{total_count} rows ({100*mapped_count/total_count:.1f}%)\n")
    
    return df


def calculate_fem_edu_20_39(df_edu):
    """
    Calculate the weighted female education percentage (20-39 years, Tertiary).
    
    For each Country and Year:
    - Numerator = Sum of Female Population aged 20-39 with Tertiary Education
    - Denominator = Sum of Total Female Population aged 20-39 (all education levels)
    - wic_fem_edu_20_39 = (Numerator / Denominator) * 100
    """
    print("=" * 60)
    print("Calculating Female Education 20-39 (Tertiary)")
    print("=" * 60)
    
    # First, check what education levels are available
    if 'education' in df_edu.columns:
        print("\nAvailable education levels:")
        print(df_edu['education'].value_counts())
        
        # Identify tertiary education levels
        # Common terms: "Post Secondary", "Bachelor", "Master", "Doctoral", etc.
        tertiary_keywords = [
            'post secondary', 'post-secondary', 'postsecondary',
            'bachelor', 'master', 'doctoral', 'doctorate',
            'tertiary', 'higher', 'university', 'college'
        ]
        
        # Filter for tertiary education
        df_edu['is_tertiary'] = df_edu['education'].str.lower().str.contains(
            '|'.join(tertiary_keywords), 
            case=False, 
            na=False
        )
        
        print(f"\nTertiary education rows: {df_edu['is_tertiary'].sum()}")
        print(f"Non-tertiary education rows: {(~df_edu['is_tertiary']).sum()}")
    else:
        print("WARNING: 'education' column not found. Checking available columns:")
        print(df_edu.columns.tolist())
        return None
    
    # Check required columns and find population value column
    required_cols = ['iso3', 'year', 'education', 'is_tertiary']
    
    # Check for epop column first (this is the standard column name from wcde)
    if 'epop' in df_edu.columns:
        value_col = 'epop'
    elif 'value' in df_edu.columns:
        value_col = 'value'
    elif 'population' in df_edu.columns:
        value_col = 'population'
    else:
        # Try to find a numeric column that looks like population
        # Exclude non-population numeric columns
        numeric_cols = df_edu.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols if c not in ['scenario', 'country_code', 'year']]
        if len(numeric_cols) > 0:
            value_col = numeric_cols[0]
            print(f"Using '{value_col}' as population value column")
        else:
            print("ERROR: Could not find population value column")
            print("Available columns:", df_edu.columns.tolist())
            return None
    
    print(f"Using '{value_col}' as population value column")
    
    # Group by iso3, year, and education status
    # Calculate numerator (tertiary) and denominator (all)
    grouped = df_edu.groupby(['iso3', 'year', 'is_tertiary'])[value_col].sum().reset_index()
    
    # Pivot to get tertiary and total separately
    pivot_df = grouped.pivot_table(
        index=['iso3', 'year'],
        columns='is_tertiary',
        values=value_col,
        fill_value=0
    )
    
    # Reset index to convert MultiIndex to columns
    pivot_df = pivot_df.reset_index()
    
    # Rename columns and calculate
    if True in pivot_df.columns:
        numerator = pivot_df[True]  # Tertiary
    else:
        numerator = pd.Series(0, index=pivot_df.index)
    
    if False in pivot_df.columns:
        non_tertiary = pivot_df[False]  # Non-tertiary
    else:
        non_tertiary = pd.Series(0, index=pivot_df.index)
    
    denominator = numerator + non_tertiary
    
    # Calculate percentage
    result_df = pd.DataFrame({
        'iso3': pivot_df['iso3'],
        'year': pivot_df['year'],
        'wic_fem_edu_20_39': (numerator / denominator * 100).replace([np.inf, -np.inf], np.nan)
    })
    
    # Remove rows where denominator is 0
    result_df = result_df[denominator > 0].copy()
    
    print(f"\nCalculated education percentages for {len(result_df)} country-year combinations")
    print(f"Mean percentage: {result_df['wic_fem_edu_20_39'].mean():.2f}%")
    print(f"Median percentage: {result_df['wic_fem_edu_20_39'].median():.2f}%")
    
    return result_df


def main():
    print("=" * 60)
    print("Merging WIC Data into Main Panel")
    print("=" * 60)
    print()
    
    # ========================================================================
    # Step 1: Load Data
    # ========================================================================
    print("Step 1: Loading data files...")
    
    if not WIC_EDUCATION_FILE.exists():
        print(f"ERROR: {WIC_EDUCATION_FILE} not found!")
        print("Please run fetch_wic_data.R first.")
        return
    
    if not WIC_TFR_FILE.exists():
        print(f"ERROR: {WIC_TFR_FILE} not found!")
        print("Please run fetch_wic_data.R first.")
        return
    
    if not MAIN_PANEL_FILE.exists():
        print(f"ERROR: {MAIN_PANEL_FILE} not found!")
        print(f"Expected location: {MAIN_PANEL_FILE}")
        return
    
    df_edu_raw = pd.read_csv(WIC_EDUCATION_FILE)
    df_tfr_raw = pd.read_csv(WIC_TFR_FILE)
    df_main = pd.read_csv(MAIN_PANEL_FILE)
    
    print(f"Loaded education data: {df_edu_raw.shape[0]:,} rows × {df_edu_raw.shape[1]} columns")
    print(f"Loaded TFR data: {df_tfr_raw.shape[0]:,} rows × {df_tfr_raw.shape[1]} columns")
    print(f"Loaded main panel: {df_main.shape[0]:,} rows × {df_main.shape[1]} columns")
    print()
    
    # ========================================================================
    # Step 2: Standardize Countries
    # ========================================================================
    print("Step 2: Standardizing country names to ISO3 codes...")
    
    # Find country column in education data
    edu_country_col = None
    for col in ['country', 'country_name', 'name', 'country_name_long']:
        if col in df_edu_raw.columns:
            edu_country_col = col
            break
    
    if edu_country_col is None:
        print("ERROR: Could not find country column in education data")
        print("Available columns:", df_edu_raw.columns.tolist())
        return
    
    df_edu_raw = standardize_countries(df_edu_raw, edu_country_col)
    
    # Find country column in TFR data
    tfr_country_col = None
    for col in ['country', 'country_name', 'name', 'country_name_long']:
        if col in df_tfr_raw.columns:
            tfr_country_col = col
            break
    
    if tfr_country_col is None:
        print("ERROR: Could not find country column in TFR data")
        print("Available columns:", df_tfr_raw.columns.tolist())
        return
    
    df_tfr_raw = standardize_countries(df_tfr_raw, tfr_country_col)
    
    # ========================================================================
    # Step 3: Calculate Education Variable
    # ========================================================================
    print("Step 3: Calculating female education percentage (20-39, Tertiary)...")
    
    # Find year column
    year_col_edu = None
    for col in ['year', 'time', 'period']:
        if col in df_edu_raw.columns:
            year_col_edu = col
            break
    
    if year_col_edu is None:
        print("ERROR: Could not find year column in education data")
        return
    
    # Rename for consistency
    if year_col_edu != 'year':
        df_edu_raw['year'] = df_edu_raw[year_col_edu]
    
    df_edu_calc = calculate_fem_edu_20_39(df_edu_raw)
    
    if df_edu_calc is None:
        print("ERROR: Failed to calculate education variable")
        return
    
    # ========================================================================
    # Step 4: Prepare TFR Data
    # ========================================================================
    print("\nStep 4: Preparing TFR data...")
    
    # Find year and value columns in TFR data
    year_col_tfr = None
    for col in ['year', 'time', 'period']:
        if col in df_tfr_raw.columns:
            year_col_tfr = col
            break
    
    if year_col_tfr is None:
        print("ERROR: Could not find year column in TFR data")
        return
    
    # Handle period format (e.g., "2020-2025") - extract start year
    if year_col_tfr == 'period':
        # Convert period to year by taking the start year
        df_tfr_raw['year'] = df_tfr_raw[year_col_tfr].str.split('-').str[0].astype(int)
        print(f"Converted period to year (using start year of period)")
    else:
        df_tfr_raw['year'] = df_tfr_raw[year_col_tfr]
    
    # Find value column
    value_col_tfr = None
    for col in ['value', 'tfr', 'total_fertility_rate']:
        if col in df_tfr_raw.columns:
            value_col_tfr = col
            break
    
    if value_col_tfr is None:
        # Try numeric columns
        numeric_cols = df_tfr_raw.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols if c not in ['year', 'iso3']]
        if len(numeric_cols) > 0:
            value_col_tfr = numeric_cols[0]
            print(f"Using '{value_col_tfr}' as TFR value column")
        else:
            print("ERROR: Could not find TFR value column")
            return
    
    df_tfr_prep = df_tfr_raw[['iso3', 'year', value_col_tfr]].copy()
    df_tfr_prep = df_tfr_prep.rename(columns={value_col_tfr: 'wic_tfr'})
    df_tfr_prep = df_tfr_prep.dropna(subset=['iso3', 'year'])
    
    print(f"Prepared TFR data: {len(df_tfr_prep)} country-year combinations")
    print()
    
    # ========================================================================
    # Step 5: Merge onto Main Panel
    # ========================================================================
    print("Step 5: Merging WIC data onto main panel...")
    
    # Left join education data
    df_main = df_main.merge(
        df_edu_calc[['iso3', 'year', 'wic_fem_edu_20_39']],
        on=['iso3', 'year'],
        how='left'
    )
    
    # Left join TFR data
    df_main = df_main.merge(
        df_tfr_prep[['iso3', 'year', 'wic_tfr']],
        on=['iso3', 'year'],
        how='left'
    )
    
    print(f"After merge: {df_main.shape[0]:,} rows × {df_main.shape[1]} columns")
    
    # Report coverage BEFORE interpolation
    edu_coverage_before = df_main['wic_fem_edu_20_39'].notna().sum()
    tfr_coverage_before = df_main['wic_tfr'].notna().sum()
    print(f"Education data coverage BEFORE interpolation: {edu_coverage_before:,} rows ({100*edu_coverage_before/len(df_main):.1f}%)")
    print(f"TFR data coverage BEFORE interpolation: {tfr_coverage_before:,} rows ({100*tfr_coverage_before/len(df_main):.1f}%)")
    print()
    
    # ========================================================================
    # Step 6: Linear Interpolation
    # ========================================================================
    print("Step 6: Applying linear interpolation to fill 5-year gaps...")
    
    # Sort by iso3 and year to ensure proper ordering for interpolation
    df_main = df_main.sort_values(['iso3', 'year']).reset_index(drop=True)
    
    # Group by iso3 and interpolate within each country
    # This fills gaps between 5-year intervals (e.g., 2020, 2025 -> 2021, 2022, 2023, 2024)
    wic_cols = ['wic_fem_edu_20_39', 'wic_tfr']
    
    for col in wic_cols:
        if col in df_main.columns:
            # Interpolate within each country group
            df_main[col] = df_main.groupby('iso3')[col].transform(
                lambda x: x.interpolate(method='linear', limit_direction='both')
            )
    
    # Report coverage AFTER interpolation
    edu_coverage_after = df_main['wic_fem_edu_20_39'].notna().sum()
    tfr_coverage_after = df_main['wic_tfr'].notna().sum()
    print(f"Education data coverage AFTER interpolation: {edu_coverage_after:,} rows ({100*edu_coverage_after/len(df_main):.1f}%)")
    print(f"  Improvement: +{edu_coverage_after - edu_coverage_before:,} rows (+{100*(edu_coverage_after - edu_coverage_before)/len(df_main):.1f}%)")
    print(f"TFR data coverage AFTER interpolation: {tfr_coverage_after:,} rows ({100*tfr_coverage_after/len(df_main):.1f}%)")
    print(f"  Improvement: +{tfr_coverage_after - tfr_coverage_before:,} rows (+{100*(tfr_coverage_after - tfr_coverage_before)/len(df_main):.1f}%)")
    print()
    
    # ========================================================================
    # Step 7: Create Final Variables
    # ========================================================================
    print("Step 7: Creating final variables with fallback logic...")
    
    # Create tfr_final: Use WIC TFR (interpolated) if valid, else use existing tfr
    df_main['tfr_final'] = df_main['wic_tfr'].fillna(df_main['tfr'])
    
    # Create fem_edu_final: Use new wic_fem_edu_20_39 (interpolated) if valid, else use existing fem_edu
    df_main['fem_edu_final'] = df_main['wic_fem_edu_20_39'].fillna(df_main['fem_edu'])
    
    print(f"tfr_final: {df_main['tfr_final'].notna().sum():,} non-null values")
    print(f"fem_edu_final: {df_main['fem_edu_final'].notna().sum():,} non-null values")
    print()
    
    # ========================================================================
    # Step 8: Save Final Dataset
    # ========================================================================
    print("Step 8: Saving final dataset...")
    
    df_main.to_csv(OUTPUT_FILE, index=False)
    
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Final shape: {df_main.shape[0]:,} rows × {df_main.shape[1]} columns")
    print()
    
    print("=" * 60)
    print("Merge completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
