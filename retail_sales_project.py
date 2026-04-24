# ==========================
# REAL-WORLD DATA PROJECT
# Domain: Retail Sales Analysis
# ==========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset (make sure superstore.csv is in same folder)
df = pd.read_csv('superstore.csv', encoding='latin1')

# Preprocessing
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month

df.fillna(0, inplace=True)

# EDA
sales_year = df.groupby('Year')['Sales'].sum()
sales_year.plot(kind='bar', title='Yearly Sales')
plt.show()

# Feature Engineering
features = pd.get_dummies(df[['Category', 'Region', 'Segment']], drop_first=True)
features['Discount'] = df['Discount']
features['Quantity'] = df['Quantity']

target = df['Sales']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Visualization
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Actual vs Predicted Sales')
plt.show()

print("Project Completed Successfully!")
