import argparse
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
from joblib import dump, load

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.pipeline import Pipeline as SkPipe
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# -----------------------
# Helpers (schema + cleaning)
# -----------------------
RENAME_MAP = {
    "EquipmentType": "Equipment Type",
    "Material\nSpecification": "Material Spec",
    "Material\nClass": "Material Class",
    "Fluid\nName": "Process Fluid",
    "Operating Temperature": "Operating Temp (°C)",
    "Operating Pressure": "Operating Pressure (bar)",
    "Corrosion Allowance": "Corrosion Allowance (mm)",
    "Corrosion Rate": "Measured Corrosion Rate (mm/y)",
    "Is Sulfur": "Is Sulfur",
    " Sulfur High": "Sulfur High",
    "Diameter": "Diameter",
    "Initial Wall Thickness": "Initial Wall Thickness",
    "PWHT": "PWHT",
    "Insulated": "Insulated",
    "IsH2S": "IsH2S",
}

YES_TRUE = {"yes", "y", "true", "t", "1"}
YES_FALSE = {"no", "n", "false", "f", "0"}

def normalize_yes_no(series: pd.Series) -> pd.Series:
    def _map(x):
        if pd.isna(x): return np.nan
        s = str(x).strip().lower()
        if s in YES_TRUE: return "Yes"
        if s in YES_FALSE: return "No"
        return str(x)
    return series.map(_map)

def coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")

def load_and_clean(path: str, target: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_excel(path)
    if df.empty:
        raise ValueError("Loaded DataFrame is empty.")
    df = df.rename(columns=RENAME_MAP)
    for c in ["PWHT","Insulated","IsH2S","Is Sulfur","Sulfur High"]:
        if c in df.columns:
            df[c] = normalize_yes_no(df[c])
    for c in ["Diameter","Initial Wall Thickness","Corrosion Allowance (mm)",
              "Operating Temp (°C)","Operating Pressure (bar)", target]:
        if c in df.columns:
            df[c] = coerce_numeric(df[c])
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found after rename. Available: {list(df.columns)}")
    df = df[~df[target].isna()].copy()
    if df.empty:
        raise ValueError("All rows have NaN target after cleaning; nothing to train on.")
    return df

def split_features_target(df: pd.DataFrame, target: str):
    y = df[target]
    X = df.drop(columns=[target])
    return X, y

def build_pipeline(cat_features, num_features, random_state: int = 42) -> Pipeline:
    cat_pipe = SkPipe(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])
    num_pipe = SimpleImputer(strategy="median")
    pre = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_features),
            ("num", num_pipe, num_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    rf = RandomForestRegressor(random_state=random_state)
    return Pipeline([("pre", pre), ("model", rf)])

def safe_cv(n_samples: int, desired_cv: int) -> int:
    return max(2, min(desired_cv, n_samples))

def print_metrics(y_true, y_pred, tag=""):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    # Older sklearn doesn't support squared=; compute RMSE manually:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{tag} -> R2: {r2:.4f} | MAE: {mae:.6f} | RMSE: {rmse:.6f}")
    return r2, mae, rmse

# -----------------------
# Train command
# -----------------------
def cmd_train(args):
    df = load_and_clean(args.data, args.target)
    X, y = split_features_target(df, args.target)

    cat_features = [c for c in X.columns if X[c].dtype == "object"]
    num_features = [c for c in X.columns if c not in cat_features]

    # Force uniform string type for categoricals (avoids int/str mix)
    for c in cat_features:
        X[c] = X[c].astype(str)

    print("Categorical features:", cat_features)
    print("Numeric features:", num_features)

    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    pipe = build_pipeline(cat_features, num_features, random_state=args.random_state)

    param_grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 6, 10],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2"],
        "model__bootstrap": [True],
    }

    cv_splits = safe_cv(len(X_tr), args.cv)
    print(f"Using CV splits: {cv_splits} (train rows: {len(X_tr)})")

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=KFold(n_splits=cv_splits, shuffle=True, random_state=args.random_state),
        n_jobs=args.n_jobs,
        scoring="r2",
        verbose=1,
        refit=True,
    )
    gs.fit(X_tr, y_tr)

    print("\nBest Params:", gs.best_params_)
    best = gs.best_estimator_

    print()
    print_metrics(y_tr, best.predict(X_tr), tag="Train")
    print_metrics(y_va, best.predict(X_va), tag="Valid")

    dump(best, args.out_model)
    print(f"\nSaved trained pipeline to: {args.out_model}")

# -----------------------
# Predict command
# -----------------------
def preprocess_like_training(df: pd.DataFrame, target: str) -> pd.DataFrame:
    df = df.rename(columns=RENAME_MAP)
    for c in ["PWHT","Insulated","IsH2S","Is Sulfur","Sulfur High"]:
        if c in df.columns:
            df[c] = normalize_yes_no(df[c])
    for c in ["Diameter","Initial Wall Thickness","Corrosion Allowance (mm)",
              "Operating Temp (°C)","Operating Pressure (bar)"]:
        if c in df.columns:
            df[c] = coerce_numeric(df[c])
    # ensure categoricals are strings at inference time too
    for c in ["Equipment Type","Material Spec","Material Class","PWHT","Insulated",
              "Process Fluid","IsH2S","Is Sulfur","Sulfur High"]:
        if c in df.columns:
            df[c] = df[c].astype(str)
    if target in df.columns:
        df = df.drop(columns=[target])
    return df

def cmd_predict(args):
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")
    pipe: Pipeline = load(args.model)
    df = pd.read_excel(args.data)
    df_p = preprocess_like_training(df, target=args.target)
    preds = pipe.predict(df_p)
    out = df.copy()
    out["Predicted Corrosion Rate (mm/y)"] = preds
    out.to_excel(args.out, index=False)
    print(f"Wrote predictions → {args.out}")

# -----------------------
# CLI
# -----------------------
def main():
    ap = argparse.ArgumentParser(description="Random Forest Corrosion Rate: train / predict")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_tr = sub.add_parser("train", help="Train Random Forest model")
    ap_tr.add_argument("--data", required=True, help="Path to Excel (.xlsx)")
    ap_tr.add_argument("--target", default="Measured Corrosion Rate (mm/y)", help="Target column name")
    ap_tr.add_argument("--out-model", default="rf_corrosion.joblib", help="Output path for saved pipeline")
    ap_tr.add_argument("--test-size", type=float, default=0.2)
    ap_tr.add_argument("--cv", type=int, default=5)
    ap_tr.add_argument("--random-state", type=int, default=42)
    ap_tr.add_argument("--n-jobs", type=int, default=-1)
    ap_tr.set_defaults(func=cmd_train)

    ap_pr = sub.add_parser("predict", help="Run inference with a saved model")
    ap_pr.add_argument("--model", required=True, help="Path to saved joblib pipeline")
    ap_pr.add_argument("--data", required=True, help="Path to input Excel (.xlsx)")
    ap_pr.add_argument("--out", default="predictions.xlsx", help="Output Excel path")
    ap_pr.add_argument("--target", default="Measured Corrosion Rate (mm/y)",
                       help="(Optional) Target col name if it exists in input; it will be dropped")
    ap_pr.set_defaults(func=cmd_predict)

    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
    