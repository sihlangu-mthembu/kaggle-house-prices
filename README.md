# Kaggle: House Prices – Advanced Regression Techniques

Predict the sale price of 1,459 homes in Ames, Iowa from 79 property features.
Scored by RMSE on log price, so cheap and expensive homes count equally.
Competition: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

## Results

| Model | 5-fold CV (RMSE, log) | Kaggle public score |
|---|---|---|
| Lasso | 0.10993 | |
| ElasticNet | 0.10999 | |
| Kernel Ridge (poly) | 0.11599 | |
| Gradient Boosting (sklearn, Huber loss) | 0.11490 | |
| LightGBM | 0.11392 | |
| XGBoost | 0.11372 | |
| CatBoost | 0.11287 | |
| Blend, weights fitted on out-of-fold predictions | 0.10726 | 0.12290 |
| **Blend, equal average of all 7** | 0.10797 | **0.12274** |

The equal average scores slightly better on Kaggle than the fitted blend. That's expected: the fitted weights were tuned on the same out-of-fold predictions they're scored on, so their cross-validation score is a little optimistic. With only about 1,450 training homes, the simpler blend generalises better.

## Approach

1. **Target.** The model predicts `log1p(SalePrice)`, which matches the metric and makes the price distribution near-normal.
2. **Outliers.** It drops the two homes over 4,000 sq ft that sold below $300k (partial sales), as the dataset's author recommends.
3. **Missing values, filled by meaning.**
   - A missing `PoolQC`, `GarageType`, `BsmtQual` and the like means the house has no pool, garage or basement, so these become "None" or 0.
   - `LotFrontage` gets the median for its neighbourhood.
   - Anything else gets the most common value.
4. **Feature engineering.**
   - Quality ratings mapped to numbers: Po=1 … Ex=5, plus basement exposure, basement finish and garage finish.
   - Totals: total floor area, total bathrooms, total porch area.
   - Age since built and since remodelled, plus flags for remodelled and new-build.
   - Interactions: quality × living area, quality × total area, garage area × garage quality.
   - Has-pool, has-garage, has-basement, has-second-floor and has-fireplace flags.
   - `MSSubClass`, `MoSold` and `YrSold` treated as categories, not numbers.
5. **Two feature views.**
   - Linear models: Box-Cox on skewed numeric columns (|skew| > 0.75), one-hot categories, robust scaling. 358 features.
   - Tree models: raw numbers and label-encoded categories. 108 features.
6. **Ensemble.** Seven models, each checked with 5-fold cross-validation, then blended.

## Files

- `src/model.py`: the full pipeline. Run it with `python3 src/model.py <data dir> <out dir>`. It takes about 2 minutes on 2 CPUs.
- `submissions/`: the two submitted CSVs.
- `results-cv.json`: cross-validation scores and blend weights.

The competition data is not included; download it from the competition page.

```bash
pip install pandas numpy scipy scikit-learn lightgbm xgboost catboost
python3 src/model.py data out
```
