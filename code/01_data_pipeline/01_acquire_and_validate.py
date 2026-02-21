"""
01_acquire_and_validate.py

This script:
1. Validates the local V-Dem dataset
2. Downloads and processes World Bank indicators
3. Prepares all datasets for merging
"""

import pandas as pd
import requests
import zipfile
import io
import os
from pathlib import Path

# Configuration
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# V-Dem file path
VDEM_FILE = DATA_DIR / "V-Dem-CY-Full+Others-v15.csv"

# World Bank indicators
WB_INDICATORS = {
    "TFR": "https://api.worldbank.org/v2/country/all/indicator/SP.DYN.TFRT.IN?downloadformat=csv",
    "GDP_PPP": "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD?downloadformat=csv",
    "Education": "https://api.worldbank.org/v2/country/all/indicator/SE.TER.ENRR.FE?downloadformat=csv",
    "Urbanization": "https://api.worldbank.org/v2/country/all/indicator/SP.URB.TOTL.IN.ZS?downloadformat=csv",
    "female_labor_force": "https://api.worldbank.org/v2/country/all/indicator/SL.TLF.CACT.FE.ZS?downloadformat=csv",
    "Health_Exp": "https://api.worldbank.org/v2/country/all/indicator/SH.XPD.CHEX.GD.ZS?downloadformat=csv",
    "Edu_Exp": "https://api.worldbank.org/v2/country/all/indicator/SE.XPD.TOTL.GD.ZS?downloadformat=csv"
}


def validate_vdem_data():
    """Load and validate the V-Dem dataset."""
    print("=" * 60)
    print("Validating V-Dem Dataset")
    print("=" * 60)
    
    if not VDEM_FILE.exists():
        raise FileNotFoundError(f"V-Dem file not found at {VDEM_FILE}")
    
    print(f"Loading {VDEM_FILE}...")
    df = pd.read_csv(VDEM_FILE, low_memory=False)
    
    print(f"\nDataset shape: {df.shape[0]:,} rows Ã— {df.shape[1]} columns")
    
    # Check required columns
    required_cols = ['country_text_id', 'year', 'v2x_libdem']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    print(f"[OK] All required columns found: {required_cols}")
    
    # Rename country_text_id to iso3
    if 'country_text_id' in df.columns:
        df = df.rename(columns={'country_text_id': 'iso3'})
        print("[OK] Renamed 'country_text_id' to 'iso3'")
    
    # Save the renamed version (optional - you may want to keep original)
    # For now, we'll just note that the rename happened
    # If you want to save it, uncomment: df.to_csv(VDEM_FILE, index=False)
    
    return df


def download_and_extract(url, name):
    """
    Download a World Bank ZIP file, extract CSV, clean it, and save.
    
    Parameters:
    -----------
    url : str
        URL to the World Bank API endpoint
    name : str
        Short name for the indicator (e.g., 'TFR')
    
    Returns:
    --------
    pd.DataFrame
        The cleaned dataframe
    """
    print(f"\n{'=' * 60}")
    print(f"Downloading {name}")
    print(f"{'=' * 60}")
    print(f"URL: {url}")
    
    # Download the ZIP file
    print("Downloading ZIP file...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    
    print(f"Downloaded {len(response.content) / 1024 / 1024:.2f} MB")
    
    # Extract ZIP
    print("Extracting ZIP file...")
    with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
        file_list = zip_ref.namelist()
        
        # Find the actual data CSV (not Metadata)
        data_files = [f for f in file_list if f.endswith('.csv') and 'Metadata' not in f]
        
        if not data_files:
            raise ValueError(f"No data CSV found in ZIP. Files: {file_list}")
        
        # Use the first non-metadata CSV
        csv_filename = data_files[0]
        print(f"Found data file: {csv_filename}")
        
        # Extract and read CSV
        csv_content = zip_ref.read(csv_filename)
        
        # Read as text first to handle metadata rows
        csv_text = csv_content.decode('utf-8')
        lines = csv_text.split('\n')
        
        # World Bank files typically have 4 metadata rows, then the header, then data
        # Find where the actual data starts (usually row index 4, 0-indexed)
        # The header row typically starts with "Country Name" or "Country Code"
        header_idx = None
        for i, line in enumerate(lines[:10]):
            if 'Country Name' in line or 'Country Code' in line:
                header_idx = i
                break
        
        if header_idx is None:
            # Fallback: assume header is at row 4 (0-indexed)
            header_idx = 4
        
        # Read CSV starting from the header row
        df = pd.read_csv(io.BytesIO(csv_content), skiprows=header_idx, encoding='utf-8')
    
    print(f"Raw CSV shape: {df.shape[0]:,} rows Ã— {df.shape[1]} columns")
    print(f"[OK] Skipped {header_idx} metadata rows")
    
    # Reset index
    df = df.reset_index(drop=True)
    
    # Clean column names (remove extra whitespace)
    df.columns = df.columns.str.strip()
    
    # Save cleaned version
    output_file = DATA_DIR / f"wb_{name}.csv"
    df.to_csv(output_file, index=False)
    print(f"[OK] Saved cleaned data to {output_file}")
    print(f"Final shape: {df.shape[0]:,} rows Ã— {df.shape[1]} columns")
    
    return df


def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("Dataset Acquisition and Validation")
    print("=" * 60 + "\n")
    
    datasets = {}
    
    # 1. Validate V-Dem data
    try:
        vdem_df = validate_vdem_data()
        datasets['V-Dem'] = vdem_df
    except Exception as e:
        print(f"\n[ERROR] Error validating V-Dem data: {e}")
        raise
    
    # 2. Download World Bank indicators
    for name, url in WB_INDICATORS.items():
        try:
            df = download_and_extract(url, name)
            datasets[name] = df
        except Exception as e:
            print(f"\n[ERROR] Error downloading {name}: {e}")
            raise
    
    # 3. Final report
    print("\n" + "=" * 60)
    print("Ready for Merge - Dataset Summary")
    print("=" * 60)
    print(f"\n{'Dataset':<20} {'Rows':>15} {'Columns':>10}")
    print("-" * 45)
    
    for name, df in datasets.items():
        print(f"{name:<20} {df.shape[0]:>15,} {df.shape[1]:>10}")
    
    print("\n[OK] All datasets ready for merging!")
    print(f"\nData files saved in: {DATA_DIR.absolute()}")


if __name__ == "__main__":
    main()
