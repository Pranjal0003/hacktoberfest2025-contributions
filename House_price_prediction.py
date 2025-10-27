import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score
df1=pd.read_csv("Housing.csv")
df1
df=df1.drop(columns=["hotwaterheating","furnishingstatus"])
df
# df.info()
# df.describe()
df.isnull().sum()
df.nunique()
plt.figure(figsize=(12, 6))
df.hist(figsize=(12, 10), bins=30, edgecolor='black')
plt.suptitle("Feature Distributions", fontsize=16)
plt.show()
# OneHotEncoding

import pandas as pd

cols = ["mainroad", "guestroom", "basement", "airconditioning","prefarea"]
df = pd.get_dummies(df, columns=cols, drop_first=True)
df = df.astype({col: 'int' for col in df.select_dtypes(include=['bool']).columns})
X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

df
plt.figure(figsize=(10, 6))
sns.boxplot(x=y)
plt.title("Box Plot of House Prices")
plt.show()
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-Squared Score (R²): {r2:.2f}")
from sklearn.linear_model import Lasso
lasso_reg = Lasso(alpha=50, max_iter=100, tol=0.1)
lasso_reg.fit(X_train, y_train)
lasso_reg.score(X_test, y_test)
lasso_reg.score(X_train, y_train)
from sklearn.linear_model import Ridge
ridge_reg= Ridge(alpha=50, max_iter=100, tol=0.1)
ridge_reg.fit(X_train, y_train)
ridge_reg.score(X_test, y_test)
ridge_reg.score(X_train, y_train)
from sklearn.linear_model import ElasticNet
elasticnet_reg= ElasticNet(alpha=0.001, max_iter=100, tol=0.1)
elasticnet_reg.fit(X_train, y_train)
elasticnet_reg.score(X_test, y_test)
elasticnet_reg.score(X_train, y_train)
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
plt.figure(figsize=(10, 6))
sns.histplot(y, bins=30, kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline

# Learning curve for Random Forest
train_sizes, train_scores, test_scores = learning_curve(RandomForestRegressor(), X_train_scaled, y_train, cv=5)
plt.figure()
plt.plot(train_sizes, np.mean(train_scores, axis=1), label='Training score')
plt.plot(train_sizes, np.mean(test_scores, axis=1), label='Cross-validation score')
plt.title('Learning Curve')
plt.xlabel('Training Size')
plt.ylabel('Score')
plt.legend()
plt.show()

# Validation curve for Ridge Regression
param_range = np.logspace(-3, 3, 7)
train_scores, test_scores = validation_curve(Ridge(), X_train_scaled, y_train, param_name='alpha', param_range=param_range, cv=5)
plt.figure()
plt.plot(param_range, np.mean(train_scores, axis=1), label='Training score')
plt.plot(param_range, np.mean(test_scores, axis=1), label='Cross-validation score')
plt.title('Validation Curve')
plt.xlabel('Alpha')
plt.ylabel('Score')
plt.xscale('log')
plt.legend()
plt.show()

