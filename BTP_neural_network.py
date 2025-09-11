# --- Neural Network for Corrosion Rate (MLPRegressor) ---

import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ========= 1) LOAD DATA =========
file_path = r"D:\CODING\BTP\BTP_2.xlsx"   # <-- put your real path here
df = pd.read_excel(file_path)

# (Optional but robust) normalize any funky header line breaks from Excel/HTML
def normalize_cols(cols):
    out = []
    for c in cols:
        c = str(c).replace('\r\n', '\n').replace('&#10;', '\n').strip()
        out.append(c)
    return out

df.columns = normalize_cols(df.columns)

# Convert object columns to string (prevents mixed-type encoder errors)
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].astype(str)

# Ensure target is numeric (coerce any stray text to NaN, then drop if any)
df["Corrosion Rate"] = pd.to_numeric(df["Corrosion Rate"], errors="coerce")
df = df.dropna(subset=["Corrosion Rate"]).reset_index(drop=True)

# ========= 2) FEATURES / TARGET =========
X = df.drop("Corrosion Rate", axis=1)
y = df["Corrosion Rate"]

categorical_cols = [c for c in X.columns if X[c].dtype == "object"]
numerical_cols  = [c for c in X.columns if X[c].dtype != "object"]

# ========= 3) PREPROCESSOR =========
# - OneHot for categoricals
# - Standardize numeric features (helps neural nets)
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols),
    ],
    remainder="drop",
)

# ========= 4) MODEL (Neural Network) =========
# Early stopping uses a validation split internally (validation_fraction)
mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    learning_rate_init=1e-3,
    alpha=1e-4,                 # L2 regularization
    max_iter=1000,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=20,
    verbose=False,
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", mlp),
])

# ========= 5) TRAIN / TEST SPLIT & TRAIN =========
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

# ========= 6) EVALUATE =========
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print("MAE:", mae)
print("R² :", r2)
print(pd.DataFrame({"Actual": y_test.reset_index(drop=True),
                    "Predicted": pd.Series(y_pred)}).head(10))

# ========= 7) PREDICT ON NEW CONDITIONS =========
# IMPORTANT: the keys (column names) must exactly match your dataset's X columns.
# If your file includes \n in names (e.g., "Material\nSpecification"), keep those as-is.

new_data = pd.DataFrame([{
    "EquipmentType": "Fired Heater",
    "Material\nSpecification": "SA–312-TP347H",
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

# If your sheet uses HTML line-breaks (&#10;) in headers, normalize new_data too:
new_data.columns = normalize_cols(new_data.columns)

pred_rate = model.predict(new_data)[0]
print("Predicted Corrosion Rate (MLP):", float(pred_rate))
