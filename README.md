# Customer Churn Prediction — PostgreSQL & Machine Learning Integration

Database Management course project. Customer data is stored in PostgreSQL,
a machine learning model reads it directly via SQL and writes its predictions back.

## Setup (so far)
```bash
docker compose up -d
docker exec churn_db psql -U churn -d churndb -c "\dt"
```
PostgreSQL runs on port **5433**.

🚧 Work in progress