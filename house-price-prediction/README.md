# House Price Prediction

Predicting house sale prices from lot size, building type, condition, year built and basement area, using **Linear Regression**, **Lasso** and **Gradient Boosting** in Python and scikit-learn.

> Learning project from my BCA (AI & ML) studies. All results below are the actual outputs in the notebook.

![Actual vs predicted prices](images/actual-vs-predicted.png)

## Dataset

| | |
| --- | --- |
| File | `HousePricePrediction.csv` |
| Rows used | 1,460 houses with a known sale price |
| Target | `SalePrice` |
| Features | `MSSubClass`, `MSZoning`, `LotArea`, `LotConfig`, `BldgType`, `OverallCond`, `YearBuilt`, `YearRemodAdd`, `Exterior1st`, `BsmtFinSF2`, `TotalBsmtSF` |
| Source | This appears to be a reduced version of the Kaggle "House Prices: Advanced Regression Techniques" (Ames, Iowa) data. |

## Approach

**First version**

1. Kept only rows with a known `SalePrice` and one-hot encoded the text columns.
2. Split 70% training / 30% testing, `random_state=42`.
3. Trained `LinearRegression`, then tried `Lasso` with many alpha values and `LassoCV`.

**Improved version**

1. **Feature engineering:** `HouseAge` and `RemodAge` (years before 2010, when the houses were sold), a `Remodeled` flag, `LogLotArea` (lot area is very skewed), a `HasBsmt` flag, and `MSSubClass` treated as a category instead of a number.
2. **Log target:** the model predicts `log(SalePrice)`, because prices are right-skewed; predictions are converted back with `exp`.
3. **Gradient Boosting:** `GradientBoostingRegressor` (600 trees, learning rate 0.03, depth 3) can learn non-linear patterns a straight line cannot.
4. **Cross-validation:** 5-fold CV to check the score does not depend on one lucky split.

## Results

| Model | Test R² | MAE |
| --- | --- | --- |
| Linear Regression (first version) | 0.629 | about $33,500 |
| Lasso, alpha = 0.37 | 0.629 | |
| Linear Regression + new features + log target | 0.746 | about $25,700 |
| **Gradient Boosting + new features + log target** | **0.862** (adjusted 0.845) | **about $20,600** |

5-fold cross-validation R² for the final model: **0.808** (folds from 0.71 to 0.85).

**What this means:** the final model explains about 86% of the variation in sale prices on the test data, and is off by about $20,600 on average. Training R² is 0.936, higher than test R², so the model fits the training houses more closely than new ones (some overfitting), but the cross-validation score confirms a real improvement over the first version.

![Top 10 features](images/feature-importance.png)

House age, basement size and lot size matter most.

## Limitations and next steps

- The dataset is a reduced version without strong price signals such as living area, overall quality and neighbourhood. Adding them would likely help most.
- Tune Gradient Boosting with a grid search and compare with Random Forest and XGBoost.

## How to run

```bash
cd ML-projects/house-price-prediction
pip install -r ../requirements.txt
jupyter notebook house_price_prediction.ipynb
```
