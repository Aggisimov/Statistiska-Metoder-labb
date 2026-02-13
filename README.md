# Statistical Methods Lab – OLS Linear Regression

This project implements Ordinary Least Squares (OLS) linear regression using NumPy.

## Files

- `statproj.py`  
  Contains the LinearRegression class and statistical calculations (SSE, sample variance, standard deviation, RMSE).

- `housing.ipynb`  
  Notebook used to load the dataset and run the regression analysis.

## Dataset

To run the notebook:

1. Download `housing.csv`.
2. Place the file in the same folder as `housing.ipynb`.


## Model and Statistical Measures

The regression coefficients are estimated using Ordinary Least Squares:

β = (XᵀX)⁻¹ Xᵀy

The following statistical measures are implemented:

- SSE (Sum of Squared Errors)
- Sample variance: SSE / (n - d - 1)
- Standard deviation
- RMSE (Root Mean Squared Error)

The notebook includes:
- Single-feature regression 
- Multiple-feature regression comparison
- Changes to RMSE based on the number of features
