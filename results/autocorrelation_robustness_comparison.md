# Autocorrelation Robustness: SE Comparison

| Variable | Country-Cluster | NW(1) | NW(3) | NW(5) | NW(auto) | Driscoll-Kraay |
|----------|-----------------|-------|-------|-------|-----------|----------------|

**Model 4 (Modernity Package)**
| Variable | Country-Cluster | NW(1) | NW(3) | NW(5) | NW(auto) | Driscoll-Kraay |
|----------|-----------------|-------|-------|-------|-----------|----------------|
| Modernity Index | -0.678 (0.066) | -0.678 (0.022) | -0.678 (0.031) | -0.678 (0.036) | -0.678 (0.027) | -0.678 (0.038) |
| Democracy | -0.432 (0.338) | -0.432 (0.115) | -0.432 (0.156) | -0.432 (0.185) | -0.432 (0.138) | -0.432 (0.120) |
| Israel×Modernity | 0.840 (0.050) | 0.840 (0.018) | 0.840 (0.024) | 0.840 (0.028) | 0.840 (0.022) | 0.840 (0.035) |
| Female Labor Force | 0.008 (0.006) | 0.008 (0.002) | 0.008 (0.003) | 0.008 (0.003) | 0.008 (0.002) | 0.008 (0.001) |

**Model 5 (Interaction / Cushion Effect)**
| Variable | Country-Cluster | NW(1) | NW(3) | NW(5) | NW(auto) | Driscoll-Kraay |
|----------|-----------------|-------|-------|-------|-----------|----------------|
| Modernity Index | -0.871 (0.106) | -0.871 (0.036) | -0.871 (0.049) | -0.871 (0.058) | -0.871 (0.043) | -0.871 (0.050) |
| Democracy | -0.608 (0.401) | -0.608 (0.138) | -0.608 (0.188) | -0.608 (0.223) | -0.608 (0.166) | -0.608 (0.146) |
| Dem × Modernity | 0.480 (0.207) | 0.480 (0.074) | 0.480 (0.100) | 0.480 (0.117) | 0.480 (0.088) | 0.480 (0.071) |

*NW(auto) uses L = floor(4*(T/100)^(2/9)) with T=21 (median panel length).*

* p < 0.05, ** p < 0.01, *** p < 0.001

## Autocorrelation Decay (Within-Country Mean, Model 5 Residuals)

**Within-country mean lag-1 autocorrelation: 0.77** (cite this in paper)

*(Stacked-panel ACF = 0.93; inflated by between-country persistence — not cited in paper)*

| Lag | Within | Stacked | Lag | Within | Stacked | Lag | Within | Stacked |
|-----|--------|---------|-----|--------|---------|-----|--------|---------|
| 1 | 0.7686 | 0.9323 | 2 | 0.5788 | 0.8696 | 3 | 0.4737 | 0.8057 |
| 4 | 0.3906 | 0.7465 | 5 | 0.3218 | 0.6933 | 6 | 0.2264 | 0.6446 |
| 7 | 0.1427 | 0.5981 | 8 | 0.0328 | 0.5515 | 9 | 0.0764 | 0.5054 |
| 10 | 0.0914 | 0.4614 | 11 | 0.0885 | 0.4179 | 12 | 0.1222 | 0.3756 |
| 13 | 0.0843 | 0.3355 | 14 | 0.0403 | 0.2977 | 15 | 0.0715 | 0.2612 |

*Within = mean across countries (>=5 obs each). Stacked = single-series ACF (inflated). Paper cites within-country.*

================================================================================
VERDICT: Democracy × Modernity Interaction
================================================================================

Does the interaction (coef=+0.48, p=0.020 with country-clustering)
remain significant under autocorrelation-robust SEs?

  Country-Cluster:  SURVIVES (p<0.05)
  Newey-West (L=1): SURVIVES (p<0.05)
  Newey-West (L=3): SURVIVES (p<0.05)
  Newey-West (L=5): SURVIVES (p<0.05)
  Newey-West (auto):SURVIVES (p<0.05)
  Driscoll-Kraay:   SURVIVES (p<0.05)

=> CONFIRMED: Country-clustering is the most conservative SE estimator;
   NW/DK with parametric decay yield smaller SEs.
================================================================================