import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

# ==========================
# Load Environment Variables
# ==========================
load_dotenv()

DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_NAME = os.getenv("DB_NAME")

# ==========================
# MySQL Connection
# ==========================
engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ==========================
# Extract Data
# ==========================
def extract_data():
    """
    Extract data from MySQL database.
    """
    query = "SELECT * FROM online_shoppers;"
    df = pd.read_sql(query, engine)

    print("✅ Data extracted from MySQL")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    return df


if __name__ == "__main__":
    extract_data()