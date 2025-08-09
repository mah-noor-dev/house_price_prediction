# house_price_prediction.py
# Author: Mahnoor
# Task 6 - House Price Prediction (DevelopersHub Internship)
# Predict house prices using property features

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math

# ----------------- SETUP -----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "images")
DATA_DIR = os.path.join(BASE_DIR, "data")

# Create folders if they don't exist
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ----------------- LOAD DATA -----------------

csv_path = os.path.join(DATA_DIR, "house_data.csv")
df = pd.read_csv(csv_path)

print("📊 Dataset shape:", df.shape)
print("\n📋 Columns:", df.columns.tolist())
print("\n🔍 First few rows:\n", df.head())
print("\n🧠 Info:\n")
print(df.info())
print("\n📈 Summary statistics:\n", df.describe())

# ----------------- EXPLORATORY DATA ANALYSIS -----------------
# Price distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['price'], kde=True, color='skyblue')
plt.title("Price Distribution")
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, "price_distribution.png"))
plt.show()

# Correlation heatmap
# Correlation heatmap (numeric columns only)
numeric_df = df.select_dtypes(include=['float64', 'int64'])
plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation (Numeric Only)")
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, "correlation_heatmap.png"))
plt.show()


# Scatter plot: sqft vs price
plt.figure(figsize=(6, 4))
sns.scatterplot(x='sqft_living', y='price', data=df)
plt.title("Square Footage vs Price")
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, "sqft_vs_price.png"))
plt.show()

# ----------------- FEATURE SELECTION -----------------
features = ['sqft_living', 'bedrooms', 'bathrooms']
X = df[features]
y = df['price']

# ----------------- TRAIN / TEST SPLIT -----------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------- MODEL TRAINING -----------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------- PREDICTIONS -----------------
y_pred = model.predict(X_test)

# ----------------- EVALUATION -----------------
mae = mean_absolute_error(y_test, y_pred)
rmse = math.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n📊 Model Evaluation:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# ----------------- PLOT ACTUAL VS PREDICTED -----------------
plt.figure(figsize=(6, 4))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, "actual_vs_predicted.png"))
plt.show()

# ----------------- FEATURE IMPORTANCE -----------------
coef_df = pd.DataFrame({"Feature": features, "Coefficient": model.coef_})
print("\n📈 Feature Coefficients:\n", coef_df)

print(f"\n✅ House Price Prediction complete. All plots saved in: {IMAGE_DIR}")
