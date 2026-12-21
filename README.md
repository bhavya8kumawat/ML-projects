# Machine Learning Projects

Regression projects from my BCA (AI & ML) studies, built with Python, pandas and scikit-learn in Jupyter notebooks. Each folder has its own notebook, dataset, charts and README. All scores are the real outputs in the notebooks.

| Project | What it predicts | Model | Test R² |
| --- | --- | --- | --- |
| [Car Price Prediction](car-price-prediction) | Price of a used Ford car | Linear Regression | **0.846** (MAE about £1,375) |
| [Insurance Cost Prediction](insurance-cost-prediction) | Yearly medical insurance charges | Linear Regression + interaction feature | **0.900** |
| [House Price Prediction](house-price-prediction) | House sale price | Gradient Boosting | **0.862** (up from 0.629) |

Classification:

| Project | What it predicts | Best model | Test accuracy |
| --- | --- | --- | --- |
| [Credit Wise Loan System](credit-wise-loan-system) | Whether a loan is approved | Logistic Regression + engineered features | **0.880** (F1 0.810) |

R² is the share of the variation in the target that the model explains on unseen test data (1.0 would be perfect).

## Highlights

- **Car price:** training and test R² are almost equal (0.842 vs 0.846), so the model generalises well.
- **Insurance:** smoking status is by far the biggest driver of charges. Adding a "smoker and obese" feature lifted R² from 0.802 to 0.900.
- **House price:** feature engineering, a log target and Gradient Boosting raised R² from 0.629 to 0.862 (cross-validated 0.808).

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Run any project

```bash
git clone https://github.com/bhavya8kumawat/ML-projects.git
cd ML-projects
pip install -r requirements.txt
jupyter notebook
```

Then open the notebook inside the project folder and run the cells from top to bottom.

## Author

**Bhavya Kumawat**, BCA student specialising in AI & ML. [GitHub](https://github.com/bhavya8kumawat)
