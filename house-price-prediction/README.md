# House Price Prediction

Predicting house sale prices from lot size, building type, condition, year built and basement area, using **Linear Regression** and **Lasso** in Python and scikit-learn.

> Learning project from my BCA (AI & ML) studies. All results below are the actual outputs in the notebook. This model is still a work in progress: it does not reach my 0.80 R² target yet.

## Dataset

| | |
| --- | --- |
| File | `HousePricePrediction.csv` |
| Rows used | 1,460 houses with a known sale price |
| Target | `SalePrice` |
| Features | `MSSubClass`, `MSZoning`, `LotArea`, `LotConfig`, `BldgType`, `OverallCond`, `YearBuilt`, `YearRemodAdd`, `Exterior1st`, `BsmtFinSF2`, `TotalBsmtSF` |
| Source | This appears to be a reduced version of the Kaggle "House Prices: Advanced Regression Techniques" (Ames, Iowa) data. |

## Approach

1. Kept only rows with a known `SalePrice`.
2. One-hot encoded `MSZoning`, `LotConfig`, `BldgType` and `Exterior1st` (33 input features).
3. Split 70% training / 30% testing, `random_state=42`.
4. Trained `LinearRegression`.
5. Tried `Lasso` with many alpha values and compared test MSE, then `LassoCV` with 5-fold cross-validation.

## Results

| Model | Test R² |
| --- | --- |
| Linear Regression | **0.629** (training R² 0.606) |
| Lasso, alpha = 0.37 | 0.629 |

The model explains about 63% of the variation in sale prices. Training and test scores are close, so it is not overfitting; it is **underfitting**, because this reduced dataset leaves out strong price signals such as living area, overall quality and neighbourhood.

![Lasso alpha vs test MSE](images/lasso-alpha-vs-mse.png)

## Next steps

- Use the full Kaggle dataset with living area, overall quality and neighbourhood
- Predict `log(SalePrice)` to handle the skewed prices
- Compare with Ridge, Random Forest and Gradient Boosting using cross-validation

## How to run

```bash
cd ml-projects/house-price-prediction
pip install -r ../requirements.txt
jupyter notebook house_price_prediction.ipynb
```
