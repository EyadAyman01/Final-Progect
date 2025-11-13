import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("ALL_CARS_DATA.csv")
print("Loaded data:", df.shape)


df = df.dropna(subset=["PRICE($)"])

num_cols = ["AGE OF CAR", "MILEAGE"]

for c in num_cols:
    if c in df.columns:
        df[c].fillna(df[c].median(), inplace=True)


cat_cols = ["BRAND", "CAR TYPE", "MODEL", "MAKE ORIGIN", "STOCK TYPE"]
for c in cat_cols:
    if c in df.columns:
        df[c].fillna("Unknown", inplace=True)


if "MILEAGE" in df.columns:
    df["log_mileage"] = np.log1p(df["MILEAGE"])
else:
    df["log_mileage"] = 0


features = [
    "AGE OF CAR", "MILEAGE", "log_mileage",
    "BRAND", "CAR TYPE", "MODEL", "MAKE ORIGIN", "STOCK TYPE"
]

X = df[features]
y = df["PRICE($)"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


numeric_features = ["AGE OF CAR", "MILEAGE", "log_mileage"]
categorical_features = ["BRAND", "CAR TYPE", "MODEL", "MAKE ORIGIN", "STOCK TYPE"]

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])


model.fit(X_train, y_train)


y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MSE:", mse)
print("R²:", r2)

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Car Price Depreciation Prediction")
plt.grid(True)
plt.savefig("prediction_plot.png")
plt.show()

print("Plot saved as prediction_plot.png")
