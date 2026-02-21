# Check what the DW computation actually means in this context
import pandas as pd
import numpy as np
from pathlib import Path

_RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _RELEASE_ROOT / "data"
df = pd.read_csv(DATA_DIR / "final_regression_panel.csv")
required = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
df_clean = df.dropna(subset=required).copy()

# Check cluster size distribution
cluster_sizes = df_clean.groupby('iso3').size()
print("CLUSTER SIZE DISTRIBUTION:")
print(f"  Mean: {cluster_sizes.mean():.1f}")
print(f"  Median: {cluster_sizes.median():.1f}")
print(f"  Min: {cluster_sizes.min()}")
print(f"  Max: {cluster_sizes.max()}")
print(f"  Clusters with <5 obs: {(cluster_sizes < 5).sum()}")
print(f"  Clusters with <10 obs: {(cluster_sizes < 10).sum()}")
print(f"  Clusters with <15 obs: {(cluster_sizes < 15).sum()}")

# Show the smallest clusters
print(f"\nSmallest 10 clusters:")
for iso, n in cluster_sizes.nsmallest(10).items():
    country = df_clean[df_clean['iso3']==iso]['country_name'].iloc[0] if 'country_name' in df_clean.columns else iso
    print(f"  {iso}: {n} observations")

# Check: does the Chow test sample match?
# The paper says F(3, 1010) -- 1010 df means ~1016 obs, which matches the modern regime cluster
print(f"\nChow test df check: F(3, 1010) implies N ~ 1016")
print(f"Modern regime cluster from 22b: 1,012 obs")

# Check Israel's influence on Model 5
print("\n\nISRAEL IN MODEL 5 (no Israel x Modernity control):")
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[['log_gdp', 'urbanization', 'fem_edu']])
pca = PCA(n_components=1)
pc1 = pca.fit_transform(X_scaled).flatten()
if np.corrcoef(pc1, df_clean['log_gdp'].values)[0,1] < 0:
    pc1 = -pc1
df_clean['modernity_index'] = pc1

# Model 5 WITH Israel
m5_with = smf.ols('tfr ~ v2x_libdem * modernity_index + C(year)', 
                   data=df_clean).fit(cov_type='cluster', cov_kwds={'groups': df_clean['iso3']})

# Model 5 WITHOUT Israel  
df_no_isr = df_clean[df_clean['iso3'] != 'ISR'].copy()
m5_without = smf.ols('tfr ~ v2x_libdem * modernity_index + C(year)', 
                      data=df_no_isr).fit(cov_type='cluster', cov_kwds={'groups': df_no_isr['iso3']})

print(f"  With Israel (N={int(m5_with.nobs)}):")
print(f"    Interaction coef = {m5_with.params['v2x_libdem:modernity_index']:.3f}, p = {m5_with.pvalues['v2x_libdem:modernity_index']:.4f}")
print(f"  Without Israel (N={int(m5_without.nobs)}):")
print(f"    Interaction coef = {m5_without.params['v2x_libdem:modernity_index']:.3f}, p = {m5_without.pvalues['v2x_libdem:modernity_index']:.4f}")

# Model 5 with Israel x Modernity control ADDED BACK
df_clean['is_israel'] = (df_clean['iso3'] == 'ISR').astype(int)
df_clean['israel_x_modernity'] = df_clean['is_israel'] * df_clean['modernity_index']
m5_controlled = smf.ols('tfr ~ v2x_libdem * modernity_index + israel_x_modernity + C(year)', 
                         data=df_clean).fit(cov_type='cluster', cov_kwds={'groups': df_clean['iso3']})
print(f"  With Israel controlled (N={int(m5_controlled.nobs)}):")
print(f"    Interaction coef = {m5_controlled.params['v2x_libdem:modernity_index']:.3f}, p = {m5_controlled.pvalues['v2x_libdem:modernity_index']:.4f}")
print(f"    Israel x Mod coef = {m5_controlled.params['israel_x_modernity']:.3f}, p = {m5_controlled.pvalues['israel_x_modernity']:.4f}")

# Check interaction under country FE
print("\n\nINTERACTION UNDER COUNTRY FIXED EFFECTS:")
m5_fe = smf.ols('tfr ~ v2x_libdem * modernity_index + C(iso3) + C(year)', 
                data=df_clean).fit(cov_type='cluster', cov_kwds={'groups': df_clean['iso3']})
print(f"  Democracy coef = {m5_fe.params['v2x_libdem']:.3f}, p = {m5_fe.pvalues['v2x_libdem']:.4f}")
print(f"  Modernity coef = {m5_fe.params['modernity_index']:.3f}, p = {m5_fe.pvalues['modernity_index']:.4f}")
print(f"  Interaction coef = {m5_fe.params['v2x_libdem:modernity_index']:.3f}, p = {m5_fe.pvalues['v2x_libdem:modernity_index']:.4f}")
print(f"  R-squared = {m5_fe.rsquared:.3f}")
