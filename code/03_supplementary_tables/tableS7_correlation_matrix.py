import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/final_regression_panel.csv")
required = ['tfr', 'v2x_libdem', 'log_gdp', 'urbanization', 'fem_edu', 'female_labor_force']
df_clean = df.dropna(subset=required).copy()

# Create modernity index
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[['log_gdp', 'urbanization', 'fem_edu']])
pca = PCA(n_components=1)
pc1 = pca.fit_transform(X_scaled).flatten()
if np.corrcoef(pc1, df_clean['log_gdp'].values)[0,1] < 0:
    pc1 = -pc1
df_clean['modernity_index'] = pc1

# Correlation matrix
vars_for_corr = ['tfr', 'v2x_libdem', 'log_gdp', 'fem_edu', 'urbanization', 'female_labor_force', 'modernity_index']
labels = ['TFR', 'Democracy', 'Log GDP', 'Fem Edu', 'Urban', 'Fem LFP', 'Modernity']

corr = df_clean[vars_for_corr].corr()

# Print as markdown table (lower triangle only, standard practice)
print("### Table S7: Correlation Matrix (N = 2,989)")
print()
header = "| | " + " | ".join(labels) + " |"
sep = "|" + "|".join(["---"] * (len(labels) + 1)) + "|"
print(header)
print(sep)

for i, (var, label) in enumerate(zip(vars_for_corr, labels)):
    row = f"| **{label}** |"
    for j in range(len(vars_for_corr)):
        if j <= i:
            val = corr.iloc[i, j]
            if i == j:
                row += " 1.00 |"
            else:
                # Bold if |r| > 0.5
                if abs(val) >= 0.5:
                    row += f" **{val:.2f}** |"
                else:
                    row += f" {val:.2f} |"
        else:
            row += " |"
    print(row)

print()
print("*Note: Pearson correlations. Bold indicates |r| >= 0.50. Modernity Index is the first principal component of Log GDP, Urbanization, and Female Tertiary Education (84.8% variance explained).*")

