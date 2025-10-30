import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🔬 Corrosion Rate Prediction App")
st.markdown("This app predicts corrosion rates based on equipment operating conditions using a Random Forest model.")

# -----------------------------
# 1) Upload Dataset
# -----------------------------
uploaded_file = st.file_uploader("Upload your dataset (.xlsx)", type=["xlsx"])

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    
    # Ensure object columns are strings
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str)

    TARGET_COL = "Corrosion Rate"
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    st.success(f"✅ Data loaded successfully! Shape: {df.shape}")
    st.dataframe(df.head())

    # -----------------------------
    # 2) Split Data
    # -----------------------------
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    categorical_cols = [c for c in X.columns if X[c].dtype == "object"]
    numerical_cols = [c for c in X.columns if X[c].dtype != "object"]

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", ohe)
    ])

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    preprocessor = ColumnTransformer([
        ("cat", cat_pipeline, categorical_cols),
        ("num", num_pipeline, numerical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ))
    ])

    # -----------------------------
    # 3) Train/Test Split + Model Train
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)

    # -----------------------------
    # 4) Evaluate
    # -----------------------------
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    mask = (y_test != 0)
    mape = (np.abs((y_test[mask] - y_pred[mask]) / y_test[mask]).mean() * 100.0) if mask.any() else np.nan

    st.subheader("📊 Model Evaluation Metrics")
    st.write(f"*MAE:* {mae:.4f}")
    st.write(f"*RMSE:* {rmse:.4f}")
    st.write(f"*R² Score:* {r2:.4f}")
    st.write(f"*MAPE (%):* {mape:.2f}")

    # Show actual vs predicted
    preview = pd.DataFrame({
        "Actual": y_test.reset_index(drop=True),
        "Predicted": pd.Series(y_pred)
    })
    st.dataframe(preview.head(10))

    # -----------------------------
    # 5) User Input for New Prediction
    # -----------------------------
    st.subheader("🔍 Predict Corrosion Rate for New Equipment")

    user_input = {}
    for col in categorical_cols:
        options = list(X[col].unique())
        user_input[col] = st.selectbox(f"{col}", options)

    for col in numerical_cols:
        user_input[col] = st.number_input(f"{col}", value=float(X[col].median()))

    if st.button("Predict Corrosion Rate"):
        new_data = pd.DataFrame([user_input])
        predicted_rate = model.predict(new_data)[0]
        st.success(f"Predicted Corrosion Rate: *{predicted_rate:.4f} mm/year*")

else:
    st.info("👆 Upload an Excel file to start the prediction process.")


# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import OneHotEncoder
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_absolute_error, r2_score

# # Load dataset
# file_path = r"D:\CODING\BTP\BTP_2.xlsx"
# df = pd.read_excel(file_path)

# # Convert categorical columns to string
# for col in df.columns:
#     if df[col].dtype == "object":
#         df[col] = df[col].astype(str)

# # --- important: force target numeric (robust against Excel text cells) ---
# df["Corrosion Rate"] = pd.to_numeric(df["Corrosion Rate"], errors="coerce")

# # Features and Target
# X = df.drop("Corrosion Rate", axis=1)
# y = df["Corrosion Rate"]

# # Identify categorical & numerical columns
# categorical_cols = [col for col in X.columns if X[col].dtype == "object"]
# numerical_cols = [col for col in X.columns if X[col].dtype != "object"]

# # Preprocessor
# preprocessor = ColumnTransformer(
#     transformers=[
#         ('cat', OneHotEncoder(handle_unknown="ignore"), categorical_cols),
#         ('num', 'passthrough', numerical_cols)
#     ]
# )

# # Model pipeline
# model = Pipeline(steps=[
#     ('preprocessor', preprocessor),
#     ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
# ])

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Train
# model.fit(X_train, y_train)

# # Evaluate on test set
# y_pred = model.predict(X_test)
# mae = mean_absolute_error(y_test, y_pred)
# r2 = r2_score(y_test, y_pred)
# print("Mean Absolute Error:", mae)
# print("R² Score:", r2)

# # Show a small Actual vs Predicted preview
# print(pd.DataFrame({"Actual": y_test.reset_index(drop=True),
#                     "Predicted": pd.Series(y_pred)}).head(10))

# # ---- Predict for new equipment conditions ----
# new_data = pd.DataFrame([{
#     "EquipmentType": "Fired Heater",
#     "Material\nSpecification": "SA–312-TP347H",   # note: en dash; unseen is fine due to handle_unknown="ignore"
#     "Material\nClass": "347",
#     "Diameter": 300,
#     "Initial Wall Thickness": 12,
#     "Corrosion Allowance": 1,
#     "PWHT": "No",
#     "Insulated": "Yes",
#     "Fluid\nName": "C13-16 (Diesel)",
#     "Operating Temperature": 350,
#     "Operating Pressure": 80,
#     "IsH2S": "Yes"
# }])

# # sanity check: new_data must have the same columns (names incl. \n)
# missing = set(X.columns) - set(new_data.columns)
# extra = set(new_data.columns) - set(X.columns)
# assert not missing and not extra, f"Column mismatch.\nMissing: {missing}\nExtra: {extra}"

# predicted_rate = model.predict(new_data)
# print("Predicted Corrosion Rate:", float(predicted_rate[0]))
