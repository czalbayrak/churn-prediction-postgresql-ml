# Customer Churn Prediction — PostgreSQL & Machine Learning Integration

Database Management course project. Customer data is stored in **PostgreSQL**, a machine learning
model reads it **directly via SQL** (no CSV), predicts which customers are likely to leave (churn),
and **writes its predictions back to the database**. A Streamlit dashboard displays the results by
reading them from the database.

![Architecture](docs/architecture.png)

## Tech Stack
| Component | Technology |
|---|---|
| Database | PostgreSQL 16 (Docker) |
| Language | Python 3 |
| Data access | SQLAlchemy + psycopg2 |
| Machine learning | scikit-learn (Logistic Regression, Random Forest) |
| Dashboard | Streamlit |
| Dataset | [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers) |

## Database Tables
| Table | Purpose |
|---|---|
| `customers` | Customer data in relational form (21 columns) |
| `customers_json` | The same data as JSONB documents (GIN index) for structure comparison |
| `model_runs` | Metrics, timings and feature importances of each training run |
| `predictions` | Churn probability and risk level for every customer (model output) |
| `benchmark_results` | Relational vs JSONB query timings |

## Setup & Run
**Requirements:** Docker Desktop, Python 3.10+

```bash
# 1) Clone the repository
git clone https://github.com/czalbayrak/churn-prediction-postgresql-ml.git
cd churn-prediction-postgresql-ml

# 2) Download the dataset from Kaggle and place it in data/
#    data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# 3) Start PostgreSQL (tables are created automatically from sql/schema.sql)
docker compose up -d

# 4) Python environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 5) Load data -> train models -> run benchmark -> open dashboard
python load_data.py
python train.py
python benchmark.py
streamlit run app.py             # http://localhost:8501
```

> PostgreSQL is exposed on host port **5433** (container port 5432) to avoid conflicts with
> other local PostgreSQL instances. Connection settings are in `db.py`
> (override with the `DATABASE_URL` environment variable).

## Results
Test set: 1,409 customers (20%, stratified). Metrics for the churn class:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Training time |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7296 | 0.4941 | **0.7834** | 0.6060 | **0.8365** | **90 ms** |
| Random Forest | **0.7637** | **0.5393** | 0.7513 | **0.6279** | 0.8325 | 330 ms |

## Relational vs JSONB
Median of 20 runs:

| Operation | Relational | JSONB |
|---|---|---|
| Full fetch | 20.37 ms | 51.34 ms |
| Filter by contract | 9.83 ms | 21.61 ms |
| Group by + average | 1.39 ms | 2.27 ms |
| Load into DataFrame for ML | **25.85 ms** | 71.35 ms |
| Storage size (incl. indexes) | **1704 kB** | 9320 kB |

The relational structure was faster in every test and ~5.5× smaller on disk. For fixed-schema,
feature-based ML data, the relational model is the better fit; JSONB is preferable when the schema
is flexible.

## Useful Commands
```bash
docker exec -it churn_db psql -U churn -d churndb      # open a SQL shell
docker compose down -v                                  # remove the database completely
```
