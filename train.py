from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

DATA_PATH = Path("car data.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    target_col = next((c for c in ["selling_price", "price", "msrp"] if c in df.columns), None)
    if not target_col:
        raise ValueError(f"Price column not found in {list(df.columns)}")

    df = df.dropna(subset=[target_col]).copy()
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df[df[target_col] > 0]

    # Optional feature engineering if year exists
    for yr_col in ["year", "model_year"]:
        if yr_col in df.columns:
            df["car_age"] = (pd.Timestamp.now().year - pd.to_numeric(df[yr_col], errors="coerce")).clip(lower=0)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Drop high-cardinality free-text names if present
    for col in list(cat_cols):
        if X[col].nunique() > 50:
            cat_cols.remove(col)
            X = X.drop(columns=[col])

    preprocess = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_train_log = np.log1p(y_train)

    models = {
        "Ridge(log1p)": Ridge(alpha=1.0),
        "HistGBR(log1p)": HistGradientBoostingRegressor(max_iter=300, random_state=42),
    }

    best_preds = None
    best_r2 = -1e9
    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocess), ("model", reg)])
        pipe.fit(X_train, y_train_log)
        preds = np.expm1(pipe.predict(X_test))
        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{name:16s} | MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.4f}")
        if r2 > best_r2:
            best_r2, best_preds = r2, preds

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, best_preds, alpha=0.6)
    lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
    ax.plot(lims, lims, "--")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Car Price: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()