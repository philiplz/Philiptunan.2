import matplotlib.pyplot as plt
import numpy as np
import joblib
from textwrap import dedent

# 1) Residuals (errors) and plot
residuals = y_test - y_pred

plt.figure(figsize=(8,6))
plt.hist(residuals, bins=60, alpha=0.8)
plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Count")
plt.title("Residuals Distribution")
plt.show()

# 2) Save a ready-to-run Python script with everything in one place
script_code = dedent("""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score, mean_squared_error
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    import matplotlib.pyplot as plt

    # Load
    df = pd.read_csv("housing.csv")

    # Basic validation
    assert "median_house_value" in df.columns, "Target column missing"
    assert "ocean_proximity" in df.columns, "Categorical column missing"

    # Handle missing
    df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].median())

    # Split X/y
    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]

    # Preprocess
    categorical_features = ["ocean_proximity"]
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ], remainder="passthrough")

    # Pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Fit
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(f"R^2: {r2:.3f}")
    print(f"MSE: {mse:.0f}")

    # Plot Actual vs Predicted
    plt.figure(figsize=(8,6))
    plt.scatter(y_test, y_pred, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--', linewidth=2)
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted")
    plt.tight_layout()
    plt.show()

    # Residuals plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8,6))
    plt.hist(residuals, bins=60, alpha=0.8)
    plt.xlabel("Prediction Error (Actual - Predicted)")
    plt.ylabel("Count")
    plt.title("Residuals Distribution")
    plt.tight_layout()
    plt.show()
""")

script_path = "housing_linear_regression.py"
with open(script_path, "w", encoding="utf-8") as f:
    f.write(script_code)

# 3) Save the trained model so the user can reuse it
model_path = "linear_regression_model.pkl"
joblib.dump(model, model_path)

# 4) Save a small README
readme_text = dedent("""
    # Housing Price Prediction (Linear Regression)

    ## Files
    - `housing_linear_regression.py` — Run this to reproduce training, metrics, and plots.
    - `linear_regression_model.pkl` — Trained scikit-learn pipeline (preprocessing + LinearRegression).

    ## How to run
    1. Put `housing.csv` in the same folder as the script (if it's not already).
    2. Install requirements:
       ```bash
       pip install scikit-learn pandas matplotlib joblib
       ```
    3. Run:
       ```bash
       python housing_linear_regression.py
       ```
""")

readme_path = "README_housing_lr.txt"
with open(readme_path, "w", encoding="utf-8") as f:
    f.write(readme_text)

print("Files saved:", script_path, model_path, readme_path)
