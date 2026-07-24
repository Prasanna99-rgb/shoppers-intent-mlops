from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

from extract import extract_data
from transform import transform_data

# ==========================
# Load Environment Variables
# ==========================
load_dotenv()

PG_HOST = os.getenv("PG_HOST")
PG_PORT = os.getenv("PG_PORT")
PG_USER = os.getenv("PG_USER")
PG_PASSWORD = os.getenv("PG_PASSWORD")
PG_NAME = os.getenv("PG_NAME")

# ==========================
# PostgreSQL Connection
# ==========================
engine = create_engine(
    f"postgresql+psycopg2://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_NAME}"
)

# ==========================
# ETL Pipeline
# ==========================
def load_data():
    print("========== ETL Pipeline Started ==========")

    # Extract
    df = extract_data()

    # Transform
    df = transform_data(df)

    # Load
    df.to_sql(
        name="online_shoppers",
        con=engine,
        if_exists="replace",
        index=False
    )

    print("✅ Data loaded into PostgreSQL successfully.")
    print("========== ETL Pipeline Completed ==========")


if __name__ == "__main__":
    load_data()