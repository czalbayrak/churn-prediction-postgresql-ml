"""
STEP 2 - Database <-> Machine Learning integration

  1. Fetches the data from PostgreSQL with an SQL query (no CSV)
  2. Preprocessing: missing value imputation, normalization, one-hot encoding
  3. Trains and tests Logistic Regression and Random Forest models
  4. Writes the metrics to the model_runs table
  5. Writes a prediction for every customer BACK to the predictions table

Usage:  python train.py
"""
import json
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import text

from db import get_engine

# ---------- 1) Query used to fetch the data from the database ----------
FETCH_QUERY = """
    SELECT customer_id, gender, senior_citizen, partner, dependents, tenure,
           phone_service, multiple_lines, internet_service, online_security,
           online_backup, device_protection, tech_support, streaming_tv,
           streaming_movies, contract, paperless_billing, payment_method,
           monthly_charges, total_charges, churn
    FROM customers
"""

NUMERIC_COLS = ["tenure", "monthly_charges", "total_charges", "senior_citizen"]
CATEGORICAL_COLS = [
    "gender", "partner", "dependents", "phone_service", "multiple_lines",
    "internet_service", "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies", "contract",
    "paperless_billing", "payment_method",
]

MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ),
}


def risk_level(p: float) -> str:
    if p >= 0.7:
        return "high"
    if p >= 0.4:
        return "medium"
    return "low"


def build_preprocessor():
    # ---------- 2) Preprocessing ----------
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # empty total_charges -> median
        ("scaler", StandardScaler()),                    # normalization
    ])
    categorical = OneHotEncoder(handle_unknown="ignore")  # categories -> numeric columns
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("cat", categorical, CATEGORICAL_COLS),
    ])


def top_features(pipe, n=15):
    names = pipe.named_steps["prep"].get_feature_names_out()
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = abs(model.coef_[0])
    s = pd.Series(values, index=names).sort_values(ascending=False).head(n)
    return {k: round(float(v), 5) for k, v in s.items()}


def main():
    engine = get_engine()

    t0 = time.perf_counter()
    with engine.connect() as conn:
        df = pd.read_sql(text(FETCH_QUERY), conn)
    fetch_ms = (time.perf_counter() - t0) * 1000
    print(f"Fetched {len(df)} rows from the database ({fetch_ms:.1f} ms)")

    # NUMERIC columns arrive as Decimal -> convert to float
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = (df["churn"] == "Yes").astype(int)
    ids = df["customer_id"]

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids, test_size=0.2, stratify=y, random_state=42
    )
    test_ids = set(id_test)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  Churn rate: {y.mean():.2%}\n")

    for name, model in MODELS.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])

        # ---------- 3) Training ----------
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t0) * 1000

        # ---------- 4) Testing & metrics ----------
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_score": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }

        print("=" * 60)
        print(f"MODEL: {name}   (training time {train_ms:.0f} ms)")
        print(classification_report(y_test, y_pred, target_names=["Stays", "Churns"], digits=4))
        print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_test, y_pred))
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

        # ---------- 5) Write results BACK to the database ----------
        all_prob = pipe.predict_proba(X)[:, 1]
        all_pred = all_prob >= 0.5

        with engine.begin() as conn:
            run_id = conn.execute(text("""
                INSERT INTO model_runs (model_name, train_size, test_size, accuracy,
                    precision_score, recall, f1_score, roc_auc, fetch_time_ms,
                    train_time_ms, feature_importance)
                VALUES (:model_name, :train_size, :test_size, :accuracy, :precision_score,
                    :recall, :f1_score, :roc_auc, :fetch_ms, :train_ms, CAST(:fi AS JSONB))
                RETURNING run_id
            """), {
                "model_name": name,
                "train_size": len(X_train),
                "test_size": len(X_test),
                **{k: round(float(v), 4) for k, v in metrics.items()},
                "fetch_ms": round(fetch_ms, 2),
                "train_ms": round(train_ms, 2),
                "fi": json.dumps(top_features(pipe)),
            }).scalar_one()

            rows = [
                {
                    "run_id": run_id,
                    "cid": cid,
                    "pred": bool(pr),
                    "prob": round(float(p), 4),
                    "risk": risk_level(float(p)),
                    "is_test": cid in test_ids,
                }
                for cid, pr, p in zip(ids, all_pred, all_prob)
            ]
            conn.execute(text("""
                INSERT INTO predictions (run_id, customer_id, predicted_churn,
                    churn_probability, risk_level, is_test)
                VALUES (:run_id, :cid, :pred, :prob, :risk, :is_test)
            """), rows)

        print(f"-> run_id={run_id}: metrics saved to model_runs, {len(rows)} predictions saved to predictions\n")


if __name__ == "__main__":
    main()
