import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
file_path = r"D:\CODING\BTP\BTP_2.xlsx"
df = pd.read_excel(file_path)

# Convert categorical columns to string
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].astype(str)

# --- important: force target numeric (robust against Excel text cells) ---
df["Corrosion Rate"] = pd.to_numeric(df["Corrosion Rate"], errors="coerce")

# Features and Target
X = df.drop("Corrosion Rate", axis=1)
y = df["Corrosion Rate"]

# Identify categorical & numerical columns
categorical_cols = [col for col in X.columns if X[col].dtype == "object"]
numerical_cols = [col for col in X.columns if X[col].dtype != "object"]

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ('num', 'passthrough', numerical_cols)
    ]
)

# Model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model.fit(X_train, y_train)

# Evaluate on test set
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Absolute Error:", mae)
print("R² Score:", r2)

# Show a small Actual vs Predicted preview
print(pd.DataFrame({"Actual": y_test.reset_index(drop=True),
                    "Predicted": pd.Series(y_pred)}).head(10))

# ---- Predict for new equipment conditions ----
new_data = pd.DataFrame([{
    "EquipmentType": "Fired Heater",
    "Material\nSpecification": "SA–312-TP347H",   # note: en dash; unseen is fine due to handle_unknown="ignore"
    "Material\nClass": "347",
    "Diameter": 300,
    "Initial Wall Thickness": 12,
    "Corrosion Allowance": 1,
    "PWHT": "No",
    "Insulated": "Yes",
    "Fluid\nName": "C13-16 (Diesel)",
    "Operating Temperature": 350,
    "Operating Pressure": 80,
    "IsH2S": "Yes"
}])

# sanity check: new_data must have the same columns (names incl. \n)
missing = set(X.columns) - set(new_data.columns)
extra = set(new_data.columns) - set(X.columns)
assert not missing and not extra, f"Column mismatch.\nMissing: {missing}\nExtra: {extra}"

predicted_rate = model.predict(new_data)
print("Predicted Corrosion Rate:", float(predicted_rate[0]))
