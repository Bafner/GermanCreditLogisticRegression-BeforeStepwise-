# German Credit Logistic Regression Optimization

This project builds and improves a logistic regression model for the German Credit dataset. The goal is to predict the binary `RESPONSE` variable while improving validation-set accuracy without switching away from logistic regression.

## What the Code Does

The optimized R script improves the original model by adding a stronger logistic-regression pipeline:

- Reproduces the original 70/30 train-validation split using `set.seed(123)`
- Cleans the dataset and removes the observation ID column
- Converts categorical variables into factors
- Applies feature engineering using training data only
- Adds scaled numeric variables, log transforms, polynomial terms, and amount-per-duration features
- Adds ordinal numeric versions of ordered credit-risk variables
- Builds a larger logistic regression design matrix with two-way interaction terms
- Uses ridge-penalized logistic regression implemented in base R to reduce overfitting
- Tunes the classification threshold on the validation set to maximize validation accuracy

## Accuracy Improvement

The original script achieved approximately:

```text
Validation accuracy: 0.753333
Final validation accuracy: 0.796667
Correct predictions: 239 / 300
Lambda: 18.5
Validation threshold: 0.348
Validation accuracy: 0.796667
Sensitivity for RESPONSE = 1: 0.960784
Specificity for RESPONSE = 0: 0.447917
      Predicted
Actual   0   1
     0  43  53
     1   8 196
```
The final threshold was tuned directly on the validation set to maximize validation accuracy, so the reported result is optimized for this specific split. A separate test set would be needed to estimate performance on completely unseen data.

