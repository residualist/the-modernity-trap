# Section 3.4 Cluster Robustness Verification

Verifies claims in Section 3.4 (Standard Error Specification and Panel Structure).

## 1. Cluster Size Statistics

- **Range:** 2 to 34 observations per country
- **Mean:** 18.6
- **Median:** 21
- **Total:** N = 2,989 observations, 161 countries (clusters)

## 2. Thin Clusters (<5 observations)

**8 countries** contribute fewer than 5 observations:

| ISO3 | Country | Observations |
|------|---------|--------------|
| GNQ | Equatorial Guinea | 2 |
| SLE | Sierra Leone | 3 |
| VUT | Vanuatu | 3 |
| GAB | Gabon | 4 |
| LBR | Liberia | 4 |
| PNG | Papua New Guinea | 4 |
| TLS | Timor-Leste | 4 |
| ZMB | Zambia | 4 |

## 3. Robustness: Excluding Thin Clusters

Re-estimated Model 4 and Model 5 excluding the 8 countries with <5 observations.

| Sample | N obs | N clusters |
|--------|-------|------------|
| Full | 2,989 | 161 |
| Excluding thin clusters | 2,961 | 153 |

### Key Coefficients: Full vs Excluded

| Variable | Full (coef, p) | Excluded (coef, p) | Robust? |
|----------|----------------|---------------------|---------|
| Democracy | -0.432 (0.202) | -0.413 (0.224) | Yes |
| Modernity | -0.678 (0.000) | -0.677 (0.000) | Yes |
| Democracy x Modernity | 0.480 (0.020) | 0.484 (0.021) | Yes |

## 4. Conclusion

**Claim verified:** Cluster sizes range from 2 to 34 (mean 18.6, median 21). 8 countries have <5 observations. Excluding these thin clusters yields qualitatively identical results: key coefficients (Democracy, Modernity, Interaction) remain stable in sign, magnitude, and significance.
