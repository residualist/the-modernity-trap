# Final Analysis: Modernity and Fertility

**Using Wittgenstein Centre (WIC) High-Quality Data**

This document presents the final regression results using high-quality data from the Wittgenstein Centre for Demography and Global Human Capital (WIC). The analysis uses interpolated data to fill 5-year gaps, maximizing sample size and statistical power.

# Table 1: Main Results (Country-Clustered Standard Errors)

**Final analysis using Wittgenstein Centre (WIC) high-quality data.**

| Variable | Model 1<br>(Naive) | Model 2<br>(Wealth) | Model 3<br>(Latent Driver) | Model 4<br>(Double Lock) | Model 5<br>(Cushion/Interaction) |
|----------|-------------------|-------------------|------------------------|----------------------|------------------------------|
| Intercept | 4.299***<br>(0.203) | 12.237***<br>(0.644) | 11.074***<br>(1.023) | 3.426***<br>(0.267) | 3.707***<br>(0.170) |
| Liberal Democracy | -3.050***<br>(0.301) | -0.703*⚠<br>(0.324) | -0.678*⚠<br>(0.326) | -0.867**<br>(0.321) | -1.122**<br>(0.360) |
| Log GDP | — | -0.959***<br>(0.077) | -0.827***<br>(0.122) | — | — |
| Female Tertiary Education | — | — | -0.029**<br>(0.009) | — | — |
| Modernity Index | — | — | — | -0.683***<br>(0.059) | -0.928***<br>(0.098) |
| Democracy × Modernity | — | — | — | — | 0.582**<br>(0.185) |
| Urbanization | — | — | 0.004<br>(0.005) | — | — |
| Female Labor Force | — | — | 0.008<br>(0.005) | 0.007<br>(0.006) | — |
| Year Fixed Effects | — | — | Yes | Yes | Yes |
| R² | 0.254 | 0.607 | 0.632 | 0.594 | 0.606 |
| Observations (N) | 5,589 | 5,589 | 5,589 | 5,589 | 5,589 |
| Clusters (Countries) | 167 | 167 | 167 | 167 | 167 |

**Note:** Standard errors clustered by country to account for within-country correlation over time.

\* p < 0.05, \*\* p < 0.01, \*\*\* p < 0.001
⚠ Marginal significance (0.01 < p < 0.05)

# Table 2: Democracy Cushion Effect

**Interaction effect showing how democracy moderates the modernity-fertility relationship.**

| Effect | Coefficient | Std. Error | P-value |
|--------|-------------|------------|---------|
| Interaction (Democracy × Modernity) | 0.5824 | 0.1850 | 0.0016 |

## Effect of Modernity on TFR at Different Democracy Levels

| Democracy Level | Effect | Interpretation |
|----------------|--------|-----------------|
| Low (0.0) | -0.9275 | Effect in non-democratic countries |
| Mean (0.405) | -0.6919 | Effect at mean democracy level |
| High (1.0) | -0.3451 | Effect in fully democratic countries |

**Interpretation:** The interaction is statistically significant, indicating that democracy moderates the negative impact of modernity on fertility. The 'Democracy Cushion' effect suggests that democratic institutions provide a buffer against fertility decline.


# Summary Statistics

## Data Description

- **Total observations:** 5,589
- **Unique countries:** 167
- **Year range:** 1990 - 2023
- **Data source:** Wittgenstein Centre (WIC) with interpolation for 5-year gaps

## Model Fit Statistics

| Model | R² | Observations | Clusters |
|-------|----|--------------|----------|
| Model 1 | 0.2541 | 5,589.0 | 167 |
| Model 2 | 0.6068 | 5,589.0 | 167 |
| Model 3 | 0.6317 | 5,589.0 | 167 |
| Model 4 | 0.5944 | 5,589.0 | 167 |
| Model 5 | 0.6064 | 5,589.0 | 167 |
