# Table 3: Simpson's Paradox - Structural vs. Temporal Effects

## Clustered Standard Errors (Country-Clustered, N = clusters)

| **Specification** | **Model Type** | **Democracy (SE)** | **Education (SE)** | **R squared** | **N (Clusters)** |
|-------------------|----------------|--------------------|--------------------|--------|------------------|
| **Structural** (Cross-Country) | Pooled OLS + Year FE | -0.1557<br>(0.3468) | -0.0126***<br>(0.0027) | 0.693 | 2,989 (161) |
| **Temporal** (Within-Country) | Two-Way FE (Country + Year) | 0.1305<br>(0.2571) | 0.0048*<br>(0.0020) | 0.973 | 2,989 (161) |

**Notes:**
- Standard errors clustered by country to account for within-country serial correlation over time
- ***p < 0.001, **p < 0.01, *p < 0.05
- Structural specification: Compares across different countries in each year (does high-edu countries have lower TFR?)
- Temporal specification: Tracks changes within each country over time (does rising education within a country reduce TFR?)
- Simpson's Paradox: Education coefficient reverses sign between specifications
  - Structural (between countries): Negative coefficient indicates high-education societies have lower TFR
  - Temporal (within countries): Positive coefficient indicates rising education within a country does NOT reduce TFR
- Formula: tfr ~ v2x_libdem + fem_edu + israel_x_edu + log_gdp + urbanization + female_labor_force + [FE]
