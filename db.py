"""Shared database connection."""
import os

from sqlalchemy import create_engine

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://churn:churn123@localhost:5433/churndb",
)


def get_engine():
    return create_engine(DATABASE_URL)