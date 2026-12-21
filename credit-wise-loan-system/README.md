# Credit Wise Loan System

Predicts whether a loan application will be approved, from the applicant's income, credit score, debt-to-income ratio, savings, employment and other details.

## Steps

1. Fill missing values (mean for numbers, most frequent for categories)
2. Exploratory data analysis: class balance, income and credit score distributions, box plots for outliers
3. Label encoding and one-hot encoding of categorical columns
4. Correlation heatmap
5. Train/test split (80/20) and standard scaling
6. Train and compare Logistic Regression, KNN and Naive Bayes
7. Feature engineering (squared credit score and DTI ratio) and retrain

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.865 | 0.783 | 0.770 | 0.777 |
| KNN (k=5) | 0.760 | 0.627 | 0.525 | 0.571 |
| Naive Bayes | 0.865 | 0.804 | 0.738 | 0.769 |
| Logistic Regression + engineered features | **0.880** | 0.785 | **0.836** | **0.810** |

Naive Bayes had the best precision on the original features. After feature engineering, Logistic Regression gave the best accuracy, recall and F1.

## Dataset

`loan_approval_data.csv` (1,000 loan applications, 20 columns) is in this folder, so the notebook runs as is.
