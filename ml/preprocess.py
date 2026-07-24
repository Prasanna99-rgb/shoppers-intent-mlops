import os
import joblib
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "online_shoppers_intention.csv")

print("=" * 60)
print("SHOPPERS INTENT DATA PREPROCESSING")
print("=" * 60)

# ==========================================================
# LOAD DATASET
# ==========================================================

df = pd.read_csv(CSV_PATH)

print(f"Dataset Shape : {df.shape}")

# ==========================================================
# TARGET COLUMN
# ==========================================================

TARGET_COLUMN = "Revenue"

y = df[TARGET_COLUMN].copy()
X = df.drop(columns=[TARGET_COLUMN]).copy()

# ==========================================================
# BOOLEAN TO INTEGER
# ==========================================================

if X["Weekend"].dtype == bool:
    X["Weekend"] = X["Weekend"].astype(int)

if y.dtype == bool:
    y = y.astype(int)

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

X["Admin_Duration_Per_Page"] = (
    X["Administrative_Duration"] /
    (X["Administrative"] + 1)
)

X["Info_Duration_Per_Page"] = (
    X["Informational_Duration"] /
    (X["Informational"] + 1)
)

X["ProductRelated_Duration_Per_Page"] = (
    X["ProductRelated_Duration"] /
    (X["ProductRelated"] + 1)
)

X["Total_Pages_Visited"] = (
    X["Administrative"] +
    X["Informational"] +
    X["ProductRelated"]
)

X["Total_Duration"] = (
    X["Administrative_Duration"] +
    X["Informational_Duration"] +
    X["ProductRelated_Duration"]
)

X["ProductRelated_Page_Share"] = (
    X["ProductRelated"] /
    (X["Total_Pages_Visited"] + 1)
)

X["Visited_Informational"] = (
    X["Informational"] > 0
).astype(int)

X["Visited_Administrative"] = (
    X["Administrative"] > 0
).astype(int)

X["Has_PageValue"] = (
    X["PageValues"] > 0
).astype(int)

X["Engagement_Score"] = (
    X["PageValues"] +
    X["ProductRelated_Duration"] -
    (X["BounceRates"] * 1000)
)

print("Feature Engineering Completed")

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Train Shape : {X_train.shape}")
print(f"Test Shape  : {X_test.shape}")

# ==========================================================
# ONE HOT ENCODING
# ==========================================================

categorical_columns = [
    "Month",
    "VisitorType"
]

X_train = pd.get_dummies(
    X_train,
    columns=categorical_columns,
    drop_first=False,
    dtype=int
)

X_test = pd.get_dummies(
    X_test,
    columns=categorical_columns,
    drop_first=False,
    dtype=int
)

# ==========================================================
# ALIGN TRAIN & TEST COLUMNS
# ==========================================================

X_train, X_test = X_train.align(
    X_test,
    join="left",
    axis=1,
    fill_value=0
)

# ==========================================================
# SAVE FEATURE COLUMNS
# ==========================================================

feature_columns = X_train.columns.tolist()

joblib.dump(
    feature_columns,
    os.path.join(
        MODELS_DIR,
        "feature_columns.pkl"
    )
)

# ==========================================================
# SAVE PROCESSED DATA
# ==========================================================

X_train.to_csv(
    os.path.join(PROCESSED_DIR, "X_train_fe.csv"),
    index=False
)

X_test.to_csv(
    os.path.join(PROCESSED_DIR, "X_test_fe.csv"),
    index=False
)

y_train.to_csv(
    os.path.join(PROCESSED_DIR, "y_train.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(PROCESSED_DIR, "y_test.csv"),
    index=False
)

print("\nProcessed datasets saved successfully.")

print(f"Training Features : {X_train.shape}")
print(f"Testing Features  : {X_test.shape}")

print(f"Total Features    : {len(feature_columns)}")

print("\nSaved Files:")
print("✔ X_train_fe.csv")
print("✔ X_test_fe.csv")
print("✔ y_train.csv")
print("✔ y_test.csv")
print("✔ feature_columns.pkl")

print("\nPreprocessing Completed Successfully.")
print("=" * 60)