# Car Price Prediction

Predicting the price of a used Ford car from its model, age, mileage, engine size, fuel type, transmission, road tax and fuel economy, using **Linear Regression** in Python and scikit-learn.

> Learning project from my BCA (AI & ML) studies. All results below are the actual outputs in the notebook.

![Actual vs predicted prices](images/actual-vs-predicted.png)

## Problem statement

Used car prices depend on many things at once: how old the car is, how far it has been driven, its engine and its model. The goal is to build a regression model that estimates a fair price from these features, and to measure how close the predictions are to real listing prices.

## Objectives

- Explore the dataset and see which features relate to price
- Clean and encode the data so a model can use it
- Train a Linear Regression model and evaluate it on unseen test data
- Check for overfitting by comparing training and test scores

## Dataset

| | |
| --- | --- |
| File | `ford.csv` |
| Rows | 17,966 used Ford cars |
| Columns | 9 |
| Target | `price` (in GBP, £495 to £54,995) |
| Features | `model`, `year`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, `engineSize` |
| Source | UK used car listings (Ford). This appears to be the Ford file from the "100,000 UK Used Car Data set" shared on Kaggle. |

## Approach

1. **Exploration (EDA):** price distribution, correlation heatmap, and plots of mileage, engine size, fuel type, transmission, tax and mpg against price.
2. **Cleaning:** removed extra spaces in text columns (model, fuelType, transmission) and checked for duplicate rows (154 found).
3. **Feature engineering:** created `car_age = 2026 - year` and dropped `year`.
4. **Encoding:** one-hot encoding for `model`, `fuelType` and `transmission` (37 input features in total).
5. **Scaling:** `StandardScaler` on `mileage`, `tax`, `mpg`, `engineSize` and `car_age`.
6. **Split:** 80% training (14,372 cars), 20% testing (3,594 cars), `random_state=42`.
7. **Model:** `LinearRegression` from scikit-learn.

## Results

| Metric (test set) | Value |
| --- | --- |
| R² score | **0.846** |
| Adjusted R² | 0.844 |
| Mean Absolute Error (MAE) | £1,375 |
| Root Mean Squared Error (RMSE) | £1,859 |
| Training R² | 0.842 |

**What this means:** the model explains about 85% of the variation in car prices in the test data. On average its prediction is about £1,375 away from the real price. Training and test R² are almost the same (0.842 vs 0.846), so the model is not overfitting.

## Charts

| Price distribution | Correlation heatmap |
| --- | --- |
| ![Price distribution](images/price-distribution.png) | ![Correlation heatmap](images/correlation-heatmap.png) |

| Mileage vs price | Engine size vs price |
| --- | --- |
| ![Mileage vs price](images/mileage-vs-price.png) | ![Engine size vs price](images/engine-size-vs-price.png) |

More charts are in the [`images`](images) folder and the notebook.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Folder structure

```text
car-price-prediction/
├── car_price_prediction.ipynb   # Full workflow: EDA, preprocessing, model, evaluation
├── ford.csv                     # Dataset
├── images/                      # Charts exported from the notebook
└── README.md
```

## How to run

```bash
git clone https://github.com/bhavya8kumawat/ML-projects.git
cd ML-projects/car-price-prediction
pip install -r ../requirements.txt
jupyter notebook car_price_prediction.ipynb
```

Run the cells from top to bottom. The notebook reads `ford.csv` from the same folder.

## Limitations and future improvements

- **Data leakage:** the scaler is fitted on the whole dataset before the train/test split. It should be fitted on the training data only. The effect here is small, but it is the correct practice.
- The 154 duplicate rows were found but not removed.
- The dataset contains at least one invalid year (2060), which gives a negative car age.
- Linear Regression predicts some negative prices for very cheap cars (see the chart above). Predicting `log(price)` or using a tree-based model could fix this.
- `car_age` uses a fixed year (2026). Using the latest year in the dataset would be more robust.
- Next steps: compare with Ridge, Random Forest and Gradient Boosting, and use cross-validation.

## Author

**Bhavya Kumawat**, BCA student specialising in AI & ML. [GitHub](https://github.com/bhavya8kumawat)
