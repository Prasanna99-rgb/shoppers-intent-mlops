import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ==========================
# MySQL Configuration
# ==========================
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "12345")
DB_NAME = os.getenv("DB_NAME", "shoppers_db")

# ==========================
# CSV Path
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "online_shoppers_intention.csv")

# ==========================
# Load CSV
# ==========================
try:
    df = pd.read_csv(CSV_PATH)
    print(f"✅ Dataset loaded successfully")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
except Exception as e:
    print(f"❌ Error loading CSV: {e}")
    raise

# ==========================
# MySQL Connection
# ==========================
engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ==========================
# Upload to MySQL
# ==========================
try:
    df.to_sql(
        name="online_shoppers",
        con=engine,
        if_exists="replace",
        index=False
    )

    print("\n✅ Data successfully uploaded to MySQL.")
    print("Table Name : online_shoppers")

except Exception as e:
    print(f"❌ Upload failed: {e}")