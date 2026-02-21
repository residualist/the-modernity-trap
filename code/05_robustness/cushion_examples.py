"""
Find better examples of the interaction cushion effect in Model 5.

We want country pairs that:
1. Are at similar (high) modernity levels
2. Have different democracy levels
3. Show a meaningful predicted TFR difference from the interaction effect
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Load data
_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
INPUT_FILE = DATA_DIR / "final_regression_panel.csv"

df = pd.read_csv(INPUT_FILE)
df['is_israel'] = (df['iso3'] == 'ISR').astype(int)
df['israel_x_edu'] = df['is_israel'] * df['fem_edu']

required_vars = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
df = df[required_vars + ['year', 'iso3', 'is_israel', 'israel_x_edu']].dropna()

# Create Modernity Index
modernity_vars = ['log_gdp', 'urbanization', 'fem_edu']
X = df[modernity_vars].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=1)
pc1_scores = pca.fit_transform(X_scaled).flatten()
correlation = np.corrcoef(pc1_scores, df['log_gdp'].values)[0, 1]
if correlation < 0:
    pc1_scores = -pc1_scores
df['modernity_index'] = pc1_scores

# Run Model 5
formula = 'tfr ~ v2x_libdem * modernity_index + C(year)'
model = smf.ols(formula, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['iso3']})

# Get coefficients
intercept = model.params['Intercept']
beta_dem = model.params['v2x_libdem']
beta_mod = model.params['modernity_index']
beta_int = model.params['v2x_libdem:modernity_index']

# Get year FE for 2023 (or most recent)
year_params = [p for p in model.params.index if p.startswith('C(year)')]
year_fes = {int(p.split('.')[1].split(']')[0]): model.params[p] for p in year_params}
recent_year = max([y for y in year_fes.keys() if y <= 2023])
year_fe = year_fes[recent_year]

print("=" * 80)
print("FINDING BETTER EXAMPLES OF CUSHION EFFECT")
print("=" * 80)

# Modernity statistics
mod_mean = df['modernity_index'].mean()
mod_std = df['modernity_index'].std()

print(f"\nModernity Index Statistics:")
print(f"  Mean: {mod_mean:.4f}")
print(f"  Std: {mod_std:.4f}")
print(f"  High Modernity (+1 SD): {mod_mean + mod_std:.4f}")
print(f"  Very High Modernity (+1.5 SD): {mod_mean + 1.5*mod_std:.4f}")

def calculate_predicted_tfr(v2x_libdem, modernity_index, year_fe_val):
    """Calculate predicted TFR from Model 5."""
    return (intercept + 
            beta_dem * v2x_libdem + 
            beta_mod * modernity_index + 
            beta_int * (v2x_libdem * modernity_index) + 
            year_fe_val)

# Get 2023 data for all countries
df_2023 = df[df['year'] == recent_year].copy()
df_2023 = df_2023[['iso3', 'v2x_libdem', 'modernity_index', 'tfr']].copy()

# Filter to high modernity countries (+1 SD or higher)
high_mod_threshold = mod_mean + mod_std
df_high_mod = df_2023[df_2023['modernity_index'] >= high_mod_threshold].copy()

print(f"\nCountries at high modernity (+1 SD) in {recent_year}: {len(df_high_mod)}")

# Calculate predicted TFRs
df_high_mod['predicted_tfr'] = df_high_mod.apply(
    lambda row: calculate_predicted_tfr(row['v2x_libdem'], row['modernity_index'], year_fe),
    axis=1
)

# Sort by democracy level
df_high_mod = df_high_mod.sort_values('v2x_libdem', ascending=False)

print(f"\n{'='*80}")
print("HIGH DEMOCRACY COUNTRIES AT HIGH MODERNITY")
print(f"{'='*80}")
print(f"\n{'Country':<15} {'Democracy':<12} {'Modernity':<12} {'Pred TFR':<12} {'Actual TFR':<12} {'SDs above mean':<15}")
print("-" * 80)

high_dem_countries = df_high_mod[df_high_mod['v2x_libdem'] >= 0.75].head(10)
for _, row in high_dem_countries.iterrows():
    sds_above = (row['modernity_index'] - mod_mean) / mod_std
    print(f"{row['iso3']:<15} {row['v2x_libdem']:<12.3f} {row['modernity_index']:<12.4f} "
          f"{row['predicted_tfr']:<12.4f} {row['tfr']:<12.2f} {sds_above:<15.2f}")

print(f"\n{'='*80}")
print("MODERATE DEMOCRACY COUNTRIES AT HIGH MODERNITY")
print(f"{'='*80}")
print(f"\n{'Country':<15} {'Democracy':<12} {'Modernity':<12} {'Pred TFR':<12} {'Actual TFR':<12} {'SDs above mean':<15}")
print("-" * 80)

moderate_dem_countries = df_high_mod[(df_high_mod['v2x_libdem'] >= 0.4) & 
                                      (df_high_mod['v2x_libdem'] < 0.7)].head(10)
for _, row in moderate_dem_countries.iterrows():
    sds_above = (row['modernity_index'] - mod_mean) / mod_std
    print(f"{row['iso3']:<15} {row['v2x_libdem']:<12.3f} {row['modernity_index']:<12.4f} "
          f"{row['predicted_tfr']:<12.4f} {row['tfr']:<12.2f} {sds_above:<15.2f}")

# Find best pairs: similar modernity, different democracy
print(f"\n{'='*80}")
print("FINDING BEST COUNTRY PAIRS")
print(f"{'='*80}")
print("\nLooking for pairs with:")
print("  1. Similar modernity levels (within 0.2 SD)")
print("  2. Different democracy levels (gap > 0.2)")
print("  3. Meaningful predicted TFR difference (>0.1 children)")

best_pairs = []

for _, high_dem_row in high_dem_countries.iterrows():
    for _, mod_dem_row in moderate_dem_countries.iterrows():
        mod_diff = abs(high_dem_row['modernity_index'] - mod_dem_row['modernity_index'])
        dem_diff = high_dem_row['v2x_libdem'] - mod_dem_row['v2x_libdem']
        tfr_diff = high_dem_row['predicted_tfr'] - mod_dem_row['predicted_tfr']
        
        # Check if modernity levels are similar (within 0.2 SD = 0.32)
        if mod_diff < 0.32 and dem_diff > 0.2 and tfr_diff > 0.1:
            best_pairs.append({
                'high_dem_country': high_dem_row['iso3'],
                'high_dem_democracy': high_dem_row['v2x_libdem'],
                'high_dem_modernity': high_dem_row['modernity_index'],
                'high_dem_pred_tfr': high_dem_row['predicted_tfr'],
                'high_dem_actual_tfr': high_dem_row['tfr'],
                'mod_dem_country': mod_dem_row['iso3'],
                'mod_dem_democracy': mod_dem_row['v2x_libdem'],
                'mod_dem_modernity': mod_dem_row['modernity_index'],
                'mod_dem_pred_tfr': mod_dem_row['predicted_tfr'],
                'mod_dem_actual_tfr': mod_dem_row['tfr'],
                'modernity_diff': mod_diff,
                'democracy_diff': dem_diff,
                'tfr_diff': tfr_diff
            })

if best_pairs:
    print(f"\nFound {len(best_pairs)} good pairs:\n")
    for i, pair in enumerate(sorted(best_pairs, key=lambda x: x['tfr_diff'], reverse=True)[:10], 1):
        print(f"Pair {i}:")
        print(f"  High Democracy: {pair['high_dem_country']} (dem={pair['high_dem_democracy']:.3f}, "
              f"mod={pair['high_dem_modernity']:.4f}, pred_TFR={pair['high_dem_pred_tfr']:.4f}, "
              f"actual_TFR={pair['high_dem_actual_tfr']:.2f})")
        print(f"  Moderate Democracy: {pair['mod_dem_country']} (dem={pair['mod_dem_democracy']:.3f}, "
              f"mod={pair['mod_dem_modernity']:.4f}, pred_TFR={pair['mod_dem_pred_tfr']:.4f}, "
              f"actual_TFR={pair['mod_dem_actual_tfr']:.2f})")
        print(f"  Modernity difference: {pair['modernity_diff']:.4f} ({pair['modernity_diff']/mod_std:.2f} SD)")
        print(f"  Democracy difference: {pair['democracy_diff']:.3f}")
        print(f"  Predicted TFR difference: {pair['tfr_diff']:.4f} children")
        print()
else:
    print("\nNo pairs found with strict criteria. Relaxing constraints...")
    
    # Relax constraints
    for _, high_dem_row in high_dem_countries.iterrows():
        for _, mod_dem_row in moderate_dem_countries.iterrows():
            mod_diff = abs(high_dem_row['modernity_index'] - mod_dem_row['modernity_index'])
            dem_diff = high_dem_row['v2x_libdem'] - mod_dem_row['v2x_libdem']
            tfr_diff = high_dem_row['predicted_tfr'] - mod_dem_row['predicted_tfr']
            
            # Relaxed: within 0.5 SD, dem diff > 0.15, tfr diff > 0.05
            if mod_diff < 0.8 and dem_diff > 0.15 and tfr_diff > 0.05:
                best_pairs.append({
                    'high_dem_country': high_dem_row['iso3'],
                    'high_dem_democracy': high_dem_row['v2x_libdem'],
                    'high_dem_modernity': high_dem_row['modernity_index'],
                    'high_dem_pred_tfr': high_dem_row['predicted_tfr'],
                    'high_dem_actual_tfr': high_dem_row['tfr'],
                    'mod_dem_country': mod_dem_row['iso3'],
                    'mod_dem_democracy': mod_dem_row['v2x_libdem'],
                    'mod_dem_modernity': mod_dem_row['modernity_index'],
                    'mod_dem_pred_tfr': mod_dem_row['predicted_tfr'],
                    'mod_dem_actual_tfr': mod_dem_row['tfr'],
                    'modernity_diff': mod_diff,
                    'democracy_diff': dem_diff,
                    'tfr_diff': tfr_diff
                })
    
    if best_pairs:
        print(f"\nFound {len(best_pairs)} pairs with relaxed criteria:\n")
        for i, pair in enumerate(sorted(best_pairs, key=lambda x: x['tfr_diff'], reverse=True)[:10], 1):
            print(f"Pair {i}:")
            print(f"  High Democracy: {pair['high_dem_country']} (dem={pair['high_dem_democracy']:.3f}, "
                  f"mod={pair['high_dem_modernity']:.4f}, pred_TFR={pair['high_dem_pred_tfr']:.4f}, "
                  f"actual_TFR={pair['high_dem_actual_tfr']:.2f})")
            print(f"  Moderate Democracy: {pair['mod_dem_country']} (dem={pair['mod_dem_democracy']:.3f}, "
                  f"mod={pair['mod_dem_modernity']:.4f}, pred_TFR={pair['mod_dem_pred_tfr']:.4f}, "
                  f"actual_TFR={pair['mod_dem_actual_tfr']:.2f})")
            print(f"  Modernity difference: {pair['modernity_diff']:.4f} ({pair['modernity_diff']/mod_std:.2f} SD)")
            print(f"  Democracy difference: {pair['democracy_diff']:.3f}")
            print(f"  Predicted TFR difference: {pair['tfr_diff']:.4f} children")
            print()

# Also check at fixed high modernity level (+1 SD)
print(f"\n{'='*80}")
print("PREDICTIONS AT FIXED HIGH MODERNITY (+1 SD)")
print(f"{'='*80}")

high_mod_fixed = mod_mean + mod_std

# High democracy examples
high_dem_examples = df_high_mod[df_high_mod['v2x_libdem'] >= 0.75].head(5)
mod_dem_examples = df_high_mod[(df_high_mod['v2x_libdem'] >= 0.4) & 
                                (df_high_mod['v2x_libdem'] < 0.7)].head(5)

print(f"\nAt fixed modernity level (+1 SD = {high_mod_fixed:.4f}):")
print(f"\nHigh Democracy Countries:")
for _, row in high_dem_examples.iterrows():
    pred_at_fixed = calculate_predicted_tfr(row['v2x_libdem'], high_mod_fixed, year_fe)
    print(f"  {row['iso3']}: dem={row['v2x_libdem']:.3f}, pred_TFR={pred_at_fixed:.4f}")

print(f"\nModerate Democracy Countries:")
for _, row in mod_dem_examples.iterrows():
    pred_at_fixed = calculate_predicted_tfr(row['v2x_libdem'], high_mod_fixed, year_fe)
    print(f"  {row['iso3']}: dem={row['v2x_libdem']:.3f}, pred_TFR={pred_at_fixed:.4f}")

# Calculate marginal effect at high modernity
marginal_effect = beta_dem + beta_int * high_mod_fixed
print(f"\nMarginal effect of democracy at +1 SD modernity: {marginal_effect:.4f}")
print(f"This means: A 1-unit increase in democracy increases TFR by {marginal_effect:.4f} at high modernity")
print(f"For a 0.2 democracy difference, expected TFR difference: {marginal_effect * 0.2:.4f} children")
