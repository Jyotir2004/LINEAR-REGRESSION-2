📊 Linear Regression – House Price Prediction
📌 Overview

This project implements a Linear Regression model to predict housing prices based on multiple numerical features. The notebook demonstrates a complete machine learning workflow, including data exploration, preprocessing, model training, prediction, and evaluation.

The objective is to build a regression model that accurately estimates house prices using statistical learning techniques.

🚀 Project Workflow
1️⃣ Import Required Libraries

NumPy

Pandas

Matplotlib

Seaborn

Scikit-learn

2️⃣ Data Loading & Exploration

Load dataset using Pandas

Inspect data structure

Check for missing values

Analyze feature distributions

Visualize correlations using heatmaps

dataset.info()
dataset.describe()

3️⃣ Exploratory Data Analysis (EDA)

Distribution plots

Pairplots

Correlation heatmap

Feature relationship analysis

sns.heatmap(dataset.corr(numeric_only=True), annot=True)
plt.show()

4️⃣ Train-Test Split
from sklearn.model_selection import train_test_split

X = dataset.drop("Price", axis=1)
y = dataset["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

5️⃣ Model Building
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

6️⃣ Making Predictions
predictions = model.predict(X_test)

7️⃣ Model Evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

print("MAE:", mean_absolute_error(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2 Score:", r2_score(y_test, predictions))

📈 Evaluation Metrics Explained

MAE (Mean Absolute Error) – Average prediction error

MSE (Mean Squared Error) – Penalizes larger errors

RMSE (Root Mean Squared Error) – Error in original unit scale

R² Score – Proportion of variance explained by the model

🛠 Technologies Used

Python

Jupyter Notebook

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn
