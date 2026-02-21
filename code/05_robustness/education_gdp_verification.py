"""
40_verify_education_gdp_claim.py

Verify the claim about female tertiary enrollment and education-GDP correlation:

"Female tertiary enrollment surged from 36.0% (2000s) to 62.7% (2020s)—a 74% increase—
while the correlation between education and GDP strengthened to r=0.78, making dual-income 
households with advanced degrees the baseline for middle-class living standards (OECD, 2019, p. 25)."

Note: This script compares 2000-2009 vs 2020-2023 periods, as data quality improves 
significantly from 2000 onwards.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Load data
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
INPUT_FILE = DATA_DIR / "final_regression_panel.csv"

print("=" * 80)
print("VERIFYING EDUCATION-GDP CLAIM")
print("=" * 80)
print(f"\nData source: {INPUT_FILE}")

# Load data
df = pd.read_csv(INPUT_FILE)

print(f"\nTotal observations: {len(df):,}")
print(f"Years covered: {df['year'].min():.0f} - {df['year'].max():.0f}")

# ============================================================================
# 1. FEMALE TERTIARY ENROLLMENT: 2000s vs 2020s
# ============================================================================
print("\n" + "=" * 80)
print("1. FEMALE TERTIARY ENROLLMENT TREND")
print("=" * 80)

# Filter to 2000s (2000-2009) - period with improved data quality
df_2000s = df[(df['year'] >= 2000) & (df['year'] <= 2009) & (df['fem_edu'].notna())]
fem_edu_2000s = df_2000s['fem_edu'].mean()

# Filter to 2020s (2020-2023, or latest available)
df_2020s = df[(df['year'] >= 2020) & (df['fem_edu'].notna())]
fem_edu_2020s = df_2020s['fem_edu'].mean()

# Calculate increase
absolute_increase = fem_edu_2020s - fem_edu_2000s
percent_increase = (absolute_increase / fem_edu_2000s) * 100

print(f"\n2000s (2000-2009) average:")
print(f"  Female tertiary enrollment: {fem_edu_2000s:.2f}%")
print(f"  Observations: {len(df_2000s):,}")
print(f"  Countries: {df_2000s['country_name'].nunique():.0f}")

print(f"\n2020s (2020-{df['year'].max():.0f}) average:")
print(f"  Female tertiary enrollment: {fem_edu_2020s:.2f}%")
print(f"  Observations: {len(df_2020s):,}")
print(f"  Countries: {df_2020s['country_name'].nunique():.0f}")

print(f"\nChange:")
print(f"  Absolute increase: +{absolute_increase:.2f} percentage points")
print(f"  Percent increase: {percent_increase:.1f}%")

# Claimed values (updated for 2000s baseline)
claimed_2000s = 36.0
claimed_2020s = 62.7
claimed_increase_pct = 74

print(f"\n" + "-" * 80)
print("VERIFICATION:")
print(f"  Claimed 2000s: {claimed_2000s}%")
print(f"  Actual 2000s:  {fem_edu_2000s:.2f}%")
print(f"  Difference:    {abs(fem_edu_2000s - claimed_2000s):.2f} percentage points")
print(f"  {'[MATCH]' if abs(fem_edu_2000s - claimed_2000s) < 0.5 else '[MISMATCH]'}")

print(f"\n  Claimed 2020s: {claimed_2020s}%")
print(f"  Actual 2020s:  {fem_edu_2020s:.2f}%")
print(f"  Difference:    {abs(fem_edu_2020s - claimed_2020s):.2f} percentage points")
print(f"  {'[MATCH]' if abs(fem_edu_2020s - claimed_2020s) < 2.0 else '[MISMATCH]'}")

print(f"\n  Claimed % increase: {claimed_increase_pct}%")
print(f"  Actual % increase:  {percent_increase:.1f}%")
print(f"  Difference:         {abs(percent_increase - claimed_increase_pct):.1f} percentage points")
print(f"  {'[MATCH]' if abs(percent_increase - claimed_increase_pct) < 5 else '[MISMATCH]'}")

# ============================================================================
# 2. CORRELATION BETWEEN EDUCATION AND GDP
# ============================================================================
print("\n" + "=" * 80)
print("2. EDUCATION-GDP CORRELATION")
print("=" * 80)

# Calculate correlation between fem_edu and log_gdp
df_corr = df[['fem_edu', 'log_gdp', 'country_name']].dropna()
correlation = df_corr['fem_edu'].corr(df_corr['log_gdp'])

print(f"\nCorrelation calculation:")
print(f"  Variables: Female tertiary enrollment (%) vs log(GDP per capita)")
print(f"  Sample size: {len(df_corr):,} observations")
print(f"  Countries: {df_corr['country_name'].nunique():.0f}")

print(f"\nCorrelation coefficient (r): {correlation:.3f}")

# Claimed correlation
claimed_correlation = 0.78

print(f"\n" + "-" * 80)
print("VERIFICATION:")
print(f"  Claimed correlation: r = {claimed_correlation:.2f}")
print(f"  Actual correlation:  r = {correlation:.3f}")
print(f"  Difference:          {abs(correlation - claimed_correlation):.3f}")
print(f"  {'[MATCH]' if abs(correlation - claimed_correlation) < 0.05 else '[MISMATCH]'}")

# ============================================================================
# 3. ADDITIONAL ANALYSIS: DECADE-BY-DECADE TREND
# ============================================================================
print("\n" + "=" * 80)
print("3. DECADE-BY-DECADE TREND")
print("=" * 80)

df['decade'] = (df['year'] // 10) * 10
edu_by_decade = df.groupby('decade')['fem_edu'].agg(['mean', 'median', 'count', 'std']).round(2)

print("\nFemale Tertiary Enrollment by Decade:")
print(edu_by_decade)

# ============================================================================
# 4. SUMMARY AND CONCLUSION
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY AND CONCLUSION")
print("=" * 80)

all_checks = [
    ('2000s enrollment (36.0%)', abs(fem_edu_2000s - claimed_2000s) < 0.5),
    ('2020s enrollment (62.7%)', abs(fem_edu_2020s - claimed_2020s) < 2.0),
    ('Percent increase (74%)', abs(percent_increase - claimed_increase_pct) < 5),
    ('Education-GDP correlation (r=0.78)', abs(correlation - claimed_correlation) < 0.05),
]

print("\nClaim Verification:")
for check_name, passed in all_checks:
    status = "[VERIFIED]" if passed else "[NOT VERIFIED]"
    print(f"  {check_name}: {status}")

all_verified = all(passed for _, passed in all_checks)

print(f"\n{'=' * 80}")
if all_verified:
    print("RESULT: [OK] ALL CLAIMS VERIFIED")
else:
    print("RESULT: [X] SOME CLAIMS DO NOT MATCH THE DATA")
print(f"{'=' * 80}")

# Print detailed comparison
print("\nDetailed Comparison:")
print(f"  Female tertiary enrollment:")
print(f"    2000s: Claimed {claimed_2000s}% | Actual {fem_edu_2000s:.2f}%")
print(f"    2020s: Claimed {claimed_2020s}% | Actual {fem_edu_2020s:.2f}%")
print(f"    Increase: Claimed {claimed_increase_pct}% | Actual {percent_increase:.1f}%")
print(f"\n  Education-GDP correlation:")
print(f"    Claimed: r = {claimed_correlation:.2f}")
print(f"    Actual:  r = {correlation:.3f}")
