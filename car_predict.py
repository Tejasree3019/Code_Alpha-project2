# car_price_prediction.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv(r"cardata.csv")   # Replace with your dataset name
print("Shape of Data:", df.shape)
print(df.head())

# -------------------------------
# 2. Basic Data Cleaning
# -------------------------------
# Example cleaning (customize based on dataset)
df.dropna(inplace=True)  # Remove missing values
df = df[df['Price'] > 0]  # Remove invalid prices

# Optional: feature engineering
# Example: Age of car = Current Year - Year
if 'Year' in df.columns:
    current_year = 2025
    df['Car_Age'] = current_year - df['Year']
    df.drop('Year', axis=1, inplace=True)

# -------------------------------
# 3. Define Features and Target
# -------------------------------
X = df.drop('Price', axis=1)   # Replace 'Price' with the actual target column
y = df['Price']

# Identify categorical and numerical columns
categorical_cols = [col for col in X.columns if X[col].dtype == 'object']
numerical_cols = [col for col in X.columns if X[col].dtype in ['int64','float64']]

print("Categorical:", categorical_cols)
print("Numerical:", numerical_cols)

# -------------------------------
# 4. Preprocessing & Model Pipeline
# -------------------------------
categorical_transformer = OneHotEncoder(drop='first')
numerical_transformer = StandardScaler()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# -------------------------------
# 5. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# -------------------------------
# 6. Train Model
# -------------------------------
model.fit(X_train, y_train)

# -------------------------------
# 7. Evaluate Model
# -------------------------------
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("RMSE:", rmse)
print("R² Score:", r2)

# -------------------------------
# 8. Visualization
# -------------------------------
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Price")
plt.show()
