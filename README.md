# pricing-elasticity-project
# Retail Pricing and Elasticity Project

A learning project that covers the main points of a Data Driven Merchandising (pricing and promotion) data science role: data quality, store clustering, time series, price elasticity with mixed-effects regression, non-linear price optimization, Snowflake data layers and Azure ML.

The data is synthetic, so the true elasticity of every product is known and the model can be checked against it.

## Business problem
A retail client wants to know how much sales change when price changes, and which price gives the most profit. We estimate price elasticity per product, then find the best price within business limits.

## Data
20 stores x 10 products x 104 weeks = 20,800 rows. Columns: store, prod, week, promo, price, sales. Sales follow a log-log demand formula with a known elasticity per product, a promo effect, a yearly seasonal wave, a store effect and noise.

## Steps and results
1. Synthetic data: built with a known true elasticity per product (-1.26 to -2.42).
2. Data quality: injected and then detected duplicates, missing prices, negative sales and outliers (z-score above 4). Cleaning order: duplicates, invalid values, outliers, missing values (filled with the median of that store and product).
3. Descriptive analytics: per-product price, units and revenue; raw promo lift of about 70% to 119%; a clear yearly seasonal pattern.
4. Store clustering: KMeans on scaled size, promo response and seasonality; k = 5 chosen by silhouette score (0.41). The clusters are only moderately separated because stores differ mostly in size in this data.
5. Time series: decomposition into trend, seasonality and residual, and a state space model (UnobservedComponents). Its WAPE was 5.8% against 3.1% for a last-year baseline, so the simple baseline won on this data.
6. Elasticity: log-log mixed-effects regression per product with promo, season terms and a random intercept per store. All 10 estimates were within 0.25 of the true values.
7. Price optimization: scipy SLSQP maximizes profit per product with price within +/-20% and margin of at least 15%. Unit cost is an assumption (60% of price). Expected weekly profit gain is about 11.4%, with 6 products at the +20% cap. The optimizer was checked against the closed-form optimum.
8. Snowflake: database PRICING_DB with RAW (data as received), STAGING (cleaned) and CURATED (model-ready, with revenue) schemas, loaded from Python.
9. Insights: a decision table per product (raise to cap, raise, hold) with caveats and a store-level pilot recommendation.
10. Azure ML: workspace, cleaned data registered as a versioned data asset (pricing-clean-sales).
11. Azure ML model: trained a simple log-log model on a compute instance and registered it as a model. This simple model leaves promo out, so its elasticity (-2.93 for product 0) is too large compared with the mixed-effects result (-2.07, true -2.01).

## Limits
- Data is synthetic and cost is assumed.
- Modeling was done in Colab. Azure ML was used for workspace setup, data asset registration and model registration. Deployment to an endpoint was not done.
- Row counts differ by a few rows between Snowflake (20,707) and the Azure file (20,712) because the injected problems are random and the data was rebuilt after a runtime reset.

## Tech
Python, pandas, numpy, statsmodels, scikit-learn, scipy, Snowflake, Azure Machine Learning.

## Notes
Step-by-step notes with interview explanations are kept in a separate document.
