# Linear Regression – Medical Insurance Charges Prediction

**Part 1 of my Machine Learning learning journey.** This is an ongoing practice project where I am learning both the implementation and the mathematics behind Linear Regression.

## Project Overview

- **Dataset:** Insurance dataset (1,338 rows, 7 columns)
- **Goal:** Predict medical insurance charges
- **Input features (X):** `age`, `sex`, `bmi`, `children`, `smoker`
- **Target (y):** `charges`
- **Excluded column:** `region`

## Work Completed

1. Loaded and explored the dataset using Pandas.
2. Visualized BMI vs. insurance charges, grouped by smoking status.
3. Encoded `sex` and `smoker` as numeric values.
4. Split the data into 80% training and 20% testing sets.
5. Trained a model using Scikit-learn `LinearRegression()`.
6. Predicted charges on the test set and evaluated the results.
7. Explored Feature Engineering techniques to improve model performance.
8. Compared training and testing R² scores to understand underfitting   and overfitting.

## Feature Engineering

Applied feature engineering to improve model performance.

### 1. One-Hot Encoding
- Converted `region` into numerical columns using `pd.get_dummies()`.
- Encoded `sex` and `smoker` into binary values.

### 2. Interaction Features
Created new features:
```python
X["age_smoker"] = X["age"] * X["smoker"]
X["bmi_smoker"] = X["bmi"] * X["smoker"]
```

## Model Results

| Metric | Initial Model | Feature-Engineered Model |
|---|---:|---:|
| Training R² | — | **0.8341** |
| Testing R² | **0.7811** | **0.8652** |
| Adjusted R² | **0.7770** | — |

The test R² improved from **0.7811 to 0.8652** after feature engineering.

## Underfitting & Overfitting

- **Underfitting:** Training R² is low and Testing R² is also low.
- **Overfitting:** Training R² is high, but Testing R² is significantly lower.

### Model Evaluation
```python
y_train_pred = model.predict(X_train)

r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_pred)

print("Training R²:", r2_train)
print("Testing R²:", r2_test)
```

**Observation:** Training R² = 0.8341 and Testing R² = 0.8652. The current results do not show the usual pattern of overfitting.

## Model Resultsjo reamde kare hai usko chaeck kese kare file me 


| Metric | Result |
|---|---:|
| Training samples | 1,070 |
| Testing samples | 268 |
| R² Score | **0.7811** |
| Adjusted R² | **0.7770** |

*An R² of 0.7811 means the model explains about 78.11% of the variation in insurance charges in this test set. It does not mean 78.11% prediction accuracy.*

## Mathematics Behind Linear Regression

### 1. Hypothesis Function

For one input feature:

\[
\hat{y} = \theta_0 + \theta_1 x
\]

For multiple features:

\[
\hat{y} = \theta_0 + \theta_1x_1 + \theta_2x_2 + \cdots + \theta_px_p
\]

- `ŷ`: predicted value
- `θ₀`: intercept
- `θ₁ ... θₚ`: feature coefficients
- `x₁ ... xₚ`: input features

### 2. Residual and Mean Squared Error (MSE)

\[
Residual = Actual - Predicted
\]

\[
MSE = \frac{1}{m}\sum_{i=1}^{m}(y_i - \hat{y}_i)^2
\]

MSE averages squared prediction errors. Lower MSE means smaller average squared errors on the evaluated data.

### 3. Cost Function

\[
J(\theta) = \frac{1}{2m}\sum_{i=1}^{m}(h_\theta(x^{(i)}) - y^{(i)})^2
\]

The cost function measures prediction error. The least-squares objective is to find model parameters that minimize the squared errors.

### 4. Gradient Descent (Theory)

\[
\theta_j := \theta_j - \alpha\frac{\partial J(\theta)}{\partial\theta_j}
\]

Gradient Descent updates parameters iteratively to reduce the cost. `α` is the learning rate, which controls the update size. Convergence means the cost stops decreasing significantly.

**Implementation note:** I have studied Gradient Descent theoretically, but have not implemented it manually in this notebook. The notebook uses Scikit-learn's `LinearRegression()`, which fits an Ordinary Least Squares (OLS) model.

## Tools Used

Python · Pandas · Seaborn · Scikit-learn · Jupyter Notebook

## Status

**In progress.** More Linear Regression concepts and experiments are yet to be completed. Upcoming work includes studying model coefficients, additional evaluation metrics (MAE, MSE, RMSE), actual-vs-predicted plots and residual analysis. More ML algorithms and mini-projects will follow in later parts.
