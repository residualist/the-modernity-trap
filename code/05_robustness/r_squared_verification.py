# Check the "ceiling" language vs ADF non-stationarity
# And check adjusted R² gap
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/final_regression_panel.csv")

required = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
df_clean = df.dropna(subset=required).copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[['log_gdp', 'urbanization', 'fem_edu']])
pca = PCA(n_components=1)
pc1 = pca.fit_transform(X_scaled).flatten()
if np.corrcoef(pc1, df_clean['log_gdp'].values)[0,1] < 0:
    pc1 = -pc1
df_clean['modernity_index'] = pc1

# Adjusted R² for all models
m5 = smf.ols('tfr ~ v2x_libdem * modernity_index + C(year)', 
             data=df_clean).fit(cov_type='cluster', cov_kwds={'groups': df_clean['iso3']})
print("ADJUSTED R² CHECK:")
print(f"  Model 5 R² = {m5.rsquared:.4f}")
print(f"  Model 5 Adj R² = {m5.rsquared_adj:.4f}")
print(f"  Gap: {m5.rsquared - m5.rsquared_adj:.4f}")
print(f"  Number of year dummies: {len([x for x in m5.params.index if 'C(year)' in x])}")

# Check the PCA recalculation issue in 5-year averaging
print("\n\nPCA RECALCULATION ON 5-YEAR DATA:")
print("The 18f script recalculates PCA on collapsed 5-year data.")
print("This means the Modernity Index differs between annual and 5-year specs.")
print("My initial audit used the annual PCA applied to 5-year averages (no recalc),")
print("which explains the coefficient discrepancy.")
