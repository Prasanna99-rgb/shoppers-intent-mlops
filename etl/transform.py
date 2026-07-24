import pandas as pd

# ==========================
# Transform Data
# ==========================
def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic data cleaning and transformation.
    """

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Handle missing values
    df = df.fillna(0)

    # Standardize column names
    df.columns = [col.strip() for col in df.columns]

    print("✅ Data transformed successfully")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    return df


if __name__ == "__main__":
    print("Run load.py to execute the complete ETL pipeline.")