"""
STEP 1 - Loads the Kaggle CSV file into PostgreSQL.
The CSV is used only ONCE, to fill the database.
The model always reads the data from the database with SQL.

Usage:  python load_data.py [csv_path]
"""
import json
import sys

import pandas as pd
from sqlalchemy import text

from db import get_engine

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

COLUMN_MAP = {
    "customerID": "customer_id",
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Churn": "churn",
}


def main():
    df = pd.read_csv(CSV_PATH)
    df = df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]

    # TotalCharges contains blank strings (" ") in some rows -> stored as NULL.
    # Missing values are handled later in the model's preprocessing step.
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    print(f"CSV read: {len(df)} rows, {df['total_charges'].isna().sum()} empty total_charges values")

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(
            "TRUNCATE predictions, model_runs, customers, customers_json RESTART IDENTITY CASCADE"
        ))

    # 1) Load into the relational table
    df.to_sql("customers", engine, if_exists="append", index=False, method="multi", chunksize=1000)

    # 2) Load the same data as JSONB documents
    records = json.loads(df.to_json(orient="records"))  # NaN -> null, numpy -> python types
    payload = [{"id": r.pop("customer_id"), "data": json.dumps(r)} for r in records]
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO customers_json (customer_id, data) VALUES (:id, CAST(:data AS JSONB))"),
            payload,
        )

    with engine.connect() as conn:
        n1 = conn.execute(text("SELECT COUNT(*) FROM customers")).scalar_one()
        n2 = conn.execute(text("SELECT COUNT(*) FROM customers_json")).scalar_one()
    print(f"Loaded -> customers: {n1} rows, customers_json: {n2} documents")


if __name__ == "__main__":
    main()