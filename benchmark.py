"""
STEP 3 - Relational table vs JSONB document structure comparison
The same data is stored in two different structures. Query times and the time
needed to prepare the data for the ML model are measured and saved to the
benchmark_results table.

Usage:  python benchmark.py
"""
import statistics
import time

import pandas as pd
from sqlalchemy import text

from db import get_engine

REPEATS = 20

TESTS = [
    ("full_fetch", "relational", "SELECT * FROM customers"),
    ("full_fetch", "jsonb", "SELECT customer_id, data FROM customers_json"),

    ("filter_contract", "relational",
     "SELECT * FROM customers WHERE contract = 'Month-to-month'"),
    ("filter_contract", "jsonb",
     "SELECT * FROM customers_json WHERE data @> '{\"contract\": \"Month-to-month\"}'"),

    ("avg_by_contract", "relational",
     "SELECT contract, AVG(monthly_charges) FROM customers GROUP BY contract"),
    ("avg_by_contract", "jsonb",
     "SELECT data->>'contract', AVG((data->>'monthly_charges')::numeric) "
     "FROM customers_json GROUP BY data->>'contract'"),
]


def time_query(conn, sql):
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        conn.execute(text(sql)).fetchall()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def time_to_dataframe(conn, storage):
    """Time to get model-ready data into a DataFrame (query + conversion)."""
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        if storage == "relational":
            pd.read_sql(text("SELECT * FROM customers"), conn)
        else:
            raw = pd.read_sql(text("SELECT customer_id, data FROM customers_json"), conn)
            pd.concat([raw[["customer_id"]], pd.json_normalize(raw["data"])], axis=1)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main():
    engine = get_engine()
    results = []
    with engine.connect() as conn:
        for name, storage, sql in TESTS:
            results.append((name, storage, time_query(conn, sql)))
        for storage in ("relational", "jsonb"):
            results.append(("to_dataframe_for_ml", storage, time_to_dataframe(conn, storage)))

        sizes = conn.execute(text("""
            SELECT pg_size_pretty(pg_total_relation_size('customers')),
                   pg_size_pretty(pg_total_relation_size('customers_json'))
        """)).fetchone()

    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO benchmark_results (test_name, storage_type, median_ms, repeats)
            VALUES (:t, :s, :m, :r)
        """), [{"t": n, "s": s, "m": round(m, 3), "r": REPEATS} for n, s, m in results])

    table = pd.DataFrame(results, columns=["test", "storage", "median_ms"])
    print(table.pivot(index="test", columns="storage", values="median_ms").round(2))
    print(f"\nTable sizes (incl. indexes) -> relational: {sizes[0]}, jsonb: {sizes[1]}")
    print("Results saved to the benchmark_results table.")


if __name__ == "__main__":
    main()
