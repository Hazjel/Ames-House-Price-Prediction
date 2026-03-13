# 🏡 House Price Prediction Engine

## 📌 Project Overview
This project focuses on predicting residential home prices based on the Ames Housing dataset. The goal is to build a robust machine learning regression model that accurately estimates house prices by leveraging advanced data preprocessing, feature engineering, and hyperparameter tuning techniques.

## 🛠️ Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Seaborn, Matplotlib
* **Machine Learning:** Scikit-Learn, XGBoost

## 🧠 Methodology & Workflow
1. **Exploratory Data Analysis (EDA):** Analyzed the distribution of `SalePrice` and identified key correlations. 
2. **Data Cleaning:** Handled missing values strategically. Categorical features with high missing rates were dropped or filled with "None", while numerical missing values were imputed using the median to avoid outlier bias.
3. **Feature Engineering:** Created high-impact derived features to help the model learn better:
   * `TotalSF`: Combined basement, 1st floor, and 2nd floor square footage.
   * `HouseAge`: Calculated the true age of the house at the time of sale.
4. **Categorical Encoding:** Applied One-Hot Encoding to translate categorical variables into a machine-readable format.
5. **Modeling & Tuning:** * Deployed an **XGBoost Regressor** as the core model.
   * Utilized **GridSearchCV** with 5-fold cross-validation to perform rigorous hyperparameter tuning (optimizing `n_estimators`, `max_depth`, and `learning_rate`).

## 📊 Results & Achievements
* **🏆 Official Kaggle Public Score:** **0.13282 (RMSLE)**
* **Baseline Local MAE:** $18,285.50
* **Tuned Local MAE:** **$16,305.66** *(Successfully reduced local error by ~11% through hyperparameter optimization, preventing model overfitting by restricting `max_depth` to 3).*
* **Feature Importance:** The custom-engineered feature `TotalSF` emerged as the **second most important predictor** of house prices, validating the feature engineering strategy.

## 🚀 How to Run
1. Clone this repository.
2. Ensure `train.csv` and `test.csv` are in the root directory.
3. Run the Jupyter Notebook `Ames_House_Price_Prediction.ipynb` cell by cell.
