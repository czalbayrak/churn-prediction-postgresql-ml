-- Telco Customer Churn - Database Schema (PostgreSQL 16)

-- 1) Relational table: raw customer data
CREATE TABLE IF NOT EXISTS customers (
    customer_id        VARCHAR(20) PRIMARY KEY,
    gender             VARCHAR(10),
    senior_citizen     SMALLINT,
    partner            VARCHAR(3),
    dependents         VARCHAR(3),
    tenure             INTEGER,
    phone_service      VARCHAR(3),
    multiple_lines     VARCHAR(20),
    internet_service   VARCHAR(20),
    online_security    VARCHAR(20),
    online_backup      VARCHAR(20),
    device_protection  VARCHAR(20),
    tech_support       VARCHAR(20),
    streaming_tv       VARCHAR(20),
    streaming_movies   VARCHAR(20),
    contract           VARCHAR(20),
    paperless_billing  VARCHAR(3),
    payment_method     VARCHAR(40),
    monthly_charges    NUMERIC(8,2),
    total_charges      NUMERIC(10,2),
    churn              VARCHAR(3)
);
CREATE INDEX IF NOT EXISTS idx_customers_contract ON customers(contract);
CREATE INDEX IF NOT EXISTS idx_customers_churn    ON customers(churn);

-- 2) Document table (JSONB): same data, NoSQL-style storage
CREATE TABLE IF NOT EXISTS customers_json (
    customer_id VARCHAR(20) PRIMARY KEY,
    data        JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_customers_json_gin ON customers_json USING GIN (data);

-- 3) Metrics of each model training run
CREATE TABLE IF NOT EXISTS model_runs (
    run_id             SERIAL PRIMARY KEY,
    model_name         VARCHAR(50) NOT NULL,
    trained_at         TIMESTAMP DEFAULT NOW(),
    train_size         INTEGER,
    test_size          INTEGER,
    accuracy           NUMERIC(6,4),
    precision_score    NUMERIC(6,4),
    recall             NUMERIC(6,4),
    f1_score           NUMERIC(6,4),
    roc_auc            NUMERIC(6,4),
    fetch_time_ms      NUMERIC(10,2),
    train_time_ms      NUMERIC(10,2),
    feature_importance JSONB
);

-- 4) Model outputs written back to the database
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id     SERIAL PRIMARY KEY,
    run_id            INTEGER NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    customer_id       VARCHAR(20) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    predicted_churn   BOOLEAN NOT NULL,
    churn_probability NUMERIC(5,4) NOT NULL,
    risk_level        VARCHAR(10) NOT NULL,
    is_test           BOOLEAN NOT NULL,
    predicted_at      TIMESTAMP DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_predictions_run      ON predictions(run_id);
CREATE INDEX IF NOT EXISTS idx_predictions_customer ON predictions(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_risk     ON predictions(run_id, risk_level);

-- 5) Relational vs JSONB benchmark results
CREATE TABLE IF NOT EXISTS benchmark_results (
    id           SERIAL PRIMARY KEY,
    test_name    VARCHAR(60) NOT NULL,
    storage_type VARCHAR(20) NOT NULL,
    median_ms    NUMERIC(10,3) NOT NULL,
    repeats      INTEGER NOT NULL,
    measured_at  TIMESTAMP DEFAULT NOW()
);