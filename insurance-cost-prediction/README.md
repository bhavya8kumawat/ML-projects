# Insurance Cost Prediction

Predicting a person's yearly medical insurance charges from their age, sex, BMI, number of children, smoking status and region, using **Linear Regression** in Python and scikit-learn.

> Learning project from my BCA (AI & ML) studies. All results below are the actual outputs in the notebook. This is a data science exercise, not a pricing or medical tool.

![BMI vs charges by smoking status](images/bmi-vs-charges-by-smoker.png)

## Problem statement

Insurance companies set charges based on personal risk factors. The goal is to find which factors drive the charges and build a regression model that estimates the charge for a new person.

## Objectives

- Explore how age, BMI, smoking and other factors relate to charges
- Encode categorical data and train a Linear Regression model
- Evaluate the model on unseen test data with R² and adjusted R²
- Compare two feature sets

## Dataset

| | |
| --- | --- |
| File | `insurance.csv` |
| Rows | 1,338 people (1 duplicate row removed during cleaning) |
| Columns | 7 |
| Target | `charges` (yearly medical charges in USD) |
| Features | `age`, `sex`, `bmi`, `children`, `smoker`, `region` |
| Source | This appears to be the "Medical Cost Personal Datasets" file shared on Kaggle. |

No missing values were found.

## Approach

1. **Exploration (EDA):** distributions of age, BMI and charges, counts by sex, children and region, box plots for outliers, a correlation heatmap and BMI vs charges coloured by smoking status.
2. **Cleaning:** removed duplicate rows.
3. **Encoding:** one-hot encoding for `sex` and `smoker` (model 1); in model 2, `sex` and `smoker` mapped to 0/1 and `region` one-hot encoded.
4. **Feature engineering (model 2):** a new feature `smoker_bmi30` that is 1 when a person smokes **and** has a BMI of 30 or more (obese), otherwise 0.
5. **Split:** 80% training, 20% testing, `random_state=20`.
6. **Model:** `LinearRegression` from scikit-learn, trained on two feature sets.

## Results

| Model | Features | Test R² | Adjusted R² |
| --- | --- | --- | --- |
| Model 1 | age, BMI, sex, smoker | 0.802 | 0.797 |
| Model 2 | all features + `smoker_bmi30` interaction | **0.900** | **0.897** |

**What this means:** the final model explains about 90% of the variation in insurance charges on the test data, up from 80%. The single biggest gain came from the `smoker_bmi30` feature: smokers who are also obese pay far more than either factor alone would suggest, and a plain linear model cannot learn that without help.

**Key finding:** smoking status has the strongest effect on charges. In the chart above, smokers (blue) pay much more at every BMI level, and smokers with a high BMI pay the most.

## Charts

| Charges distribution | Correlation heatmap |
| --- | --- |
| ![Charges distribution](images/charges-distribution.png) | ![Correlation heatmap](images/correlation-heatmap.png) |

| Age distribution | BMI distribution |
| --- | --- |
| ![Age distribution](images/age-distribution.png) | ![BMI distribution](images/bmi-distribution.png) |

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Folder structure

```text
insurance-cost-prediction/
├── insurance_cost_prediction.ipynb   # EDA, preprocessing, two models, evaluation
├── insurance.csv                     # Dataset
├── images/                           # Charts exported from the notebook
└── README.md
```

## How to run

```bash
git clone https://github.com/bhavya8kumawat/ML-projects.git
cd ML-projects/insurance-cost-prediction
pip install -r ../requirements.txt
jupyter notebook insurance_cost_prediction.ipynb
```

Run the cells from top to bottom. The notebook reads `insurance.csv` from the same folder.

## Limitations and future improvements

- Charges are right-skewed (a few very high values), which Linear Regression handles poorly. Predicting `log(charges)` could help.
- The `smoker_bmi30` feature captured the biggest non-linear effect. A tree-based model such as Random Forest could find other interactions on its own.
- In model 1 the scaling step is applied after the features are selected, so it does not affect the model. Linear Regression does not need scaling, but this should be cleaned up.
- Only one random train/test split was used; cross-validation would give a more reliable score.

## Author

**Bhavya Kumawat**, BCA student specialising in AI & ML. [GitHub](https://github.com/bhavya8kumawat)
