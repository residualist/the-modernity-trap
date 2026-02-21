"""
01b_acquire_education_attainment.py

This script downloads World Bank education attainment indicators.
Education attainment measures the percentage of population 25+ who have completed
a certain level of education, which is different from enrollment rates.

Following the pattern of 01_acquire_and_validate.py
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

# World Bank education attainment indicators (female, population 25+)
# These measure completed education levels, not enrollment
WB_EDUCATION_ATTAINMENT_INDICATORS = {
    "Edu_Attain_Upper_Sec_FE": {
        "code": "SE.SEC.CUAT.UP.FE.ZS",
        "url": "https://api.worldbank.org/v2/country/all/indicator/SE.SEC.CUAT.UP.FE.ZS?downloadformat=csv",
        "description": "Educational attainment, at least completed upper secondary, population 25+, female (%)"
    },
    "Edu_Attain_Post_Sec_FE": {
        "code": "SE.SEC.CUAT.PO.FE.ZS",
        "url": "https://api.worldbank.org/v2/country/all/indicator/SE.SEC.CUAT.PO.FE.ZS?downloadformat=csv",
        "description": "Educational attainment, at least completed post-secondary, population 25+, female (%)"
    },
    "Edu_Attain_Short_Cycle_Tertiary_FE": {
        "code": "SE.TER.CUAT.ST.FE.ZS",
        "url": "https://api.worldbank.org/v2/country/all/indicator/SE.TER.CUAT.ST.FE.ZS?downloadformat=csv",
        "description": "Educational attainment, at least completed short-cycle tertiary, population 25+, female (%)"
    },
    "Edu_Attain_Bachelors_FE": {
        "code": "SE.TER.CUAT.BA.FE.ZS",
        "url": "https://api.worldbank.org/v2/country/all/indicator/SE.TER.CUAT.BA.FE.ZS?downloadformat=csv",
        "description": "Educational attainment, at least completed Bachelor's or equivalent, population 25+, female (%)"
    },
    "Edu_Attain_Masters_FE": {
        "code": "SE.TER.CUAT.MS.FE.ZS",
        "url": "https://api.worldbank.org/v2/country/all/indicator/SE.TER.CUAT.MS.FE.ZS?downloadformat=csv",
        "description": "Educational attainment, at least completed Master's or equivalent, population 25+, female (%)"
    }
}


def download_and_extract(url, name, description):
    """
    Download a World Bank ZIP file, extract CSV, clean it, and save.
    
    Parameters:
    -----------
    url : str
        URL to the World Bank API endpoint
    name : str
        Short name for the indicator (e.g., 'Edu_Attain_Bachelors_FE')
    description : str
        Description of the indicator
    
    Returns:
    --------
    pd.DataFrame
        The cleaned dataframe
    """
    print(f"\n{'=' * 60}")
    print(f"Downloading {name}")
    print(f"{'=' * 60}")
    print(f"Description: {description}")
    print(f"URL: {url}")
    
    # Download the ZIP file
    print("Downloading ZIP file...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Failed to download {name}: {e}")
        return None
    
    print(f"Downloaded {len(response.content) / 1024 / 1024:.2f} MB")
    
    # Extract ZIP
    print("Extracting ZIP file...")
    try:
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            file_list = zip_ref.namelist()
            
            # Find the actual data CSV (not Metadata)
            data_files = [f for f in file_list if f.endswith('.csv') and 'Metadata' not in f]
            
            if not data_files:
                print(f"[WARNING] No data CSV found in ZIP. Files: {file_list}")
                return None
            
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
    except Exception as e:
        print(f"[ERROR] Failed to extract/parse {name}: {e}")
        return None
    
    print(f"Raw CSV shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"[OK] Skipped {header_idx} metadata rows")
    
    # Reset index
    df = df.reset_index(drop=True)
    
    # Clean column names (remove extra whitespace)
    df.columns = df.columns.str.strip()
    
    # Save cleaned version
    output_file = DATA_DIR / f"wb_{name}.csv"
    df.to_csv(output_file, index=False)
    print(f"[OK] Saved cleaned data to {output_file}")
    print(f"Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    return df


def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("Education Attainment Data Acquisition")
    print("=" * 60)
    print("\nThis script downloads World Bank education attainment indicators")
    print("(completed education levels, not enrollment rates).\n")
    
    datasets = {}
    
    # Download each education attainment indicator
    for name, info in WB_EDUCATION_ATTAINMENT_INDICATORS.items():
        try:
            df = download_and_extract(
                info['url'], 
                name, 
                info['description']
            )
            if df is not None:
                datasets[name] = df
        except Exception as e:
            print(f"\n[ERROR] Error downloading {name}: {e}")
            # Continue with other indicators even if one fails
            continue
    
    # Final report
    print("\n" + "=" * 60)
    print("Dataset Summary")
    print("=" * 60)
    print(f"\n{'Dataset':<35} {'Rows':>15} {'Columns':>10}")
    print("-" * 60)
    
    for name, df in datasets.items():
        print(f"{name:<35} {df.shape[0]:>15,} {df.shape[1]:>10}")
    
    if datasets:
        print(f"\n[OK] Successfully downloaded {len(datasets)} education attainment datasets!")
        print(f"\nData files saved in: {DATA_DIR.absolute()}")
    else:
        print("\n[WARNING] No datasets were successfully downloaded.")


if __name__ == "__main__":
    main()
