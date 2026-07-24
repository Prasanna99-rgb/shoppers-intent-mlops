import json
import joblib
import pandas as pd
from pathlib import Path

# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "final_tuned_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "final_model_metadata.json"

# ==========================================================
# LOAD MODEL
# ==========================================================

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r") as f:
    metadata = json.load(f)

FEATURE_COLUMNS = metadata["feature_columns"]
THRESHOLD = metadata["best_f1_threshold"]

print("=" * 60)
print("Model Loaded Successfully")
print("=" * 60)
print(f"Model      : {metadata['model_name']}")
print(f"Threshold  : {THRESHOLD:.2f}")
print(f"Features   : {len(FEATURE_COLUMNS)}")
print("=" * 60)


# ==========================================================
# FEATURE PREPARATION
# ==========================================================

def prepare_features(data: dict):

    df = pd.DataFrame([data])

    # ------------------------------------------------------
    # BOOLEAN TO INTEGER
    # ------------------------------------------------------

    df["Weekend"] = df["Weekend"].astype(int)

    # ------------------------------------------------------
    # MONTH ONE-HOT ENCODING
    # ------------------------------------------------------

    months = [
        "Aug",
        "Dec",
        "Feb",
        "Jul",
        "June",
        "Mar",
        "May",
        "Nov",
        "Oct",
        "Sep",
    ]

    month = df.pop("Month").iloc[0]

    for m in months:
        df[f"Month_{m}"] = 1 if month == m else 0

    # ------------------------------------------------------
    # VISITOR TYPE ONE-HOT ENCODING
    # ------------------------------------------------------

    visitor = df.pop("VisitorType").iloc[0]

    visitor_types = [
        "New_Visitor",
        "Other",
        "Returning_Visitor",
    ]

    for v in visitor_types:
        df[f"VisitorType_{v}"] = 1 if visitor == v else 0

    # ------------------------------------------------------
    # FEATURE ENGINEERING
    # ------------------------------------------------------

    df["Admin_Duration_Per_Page"] = (
        df["Administrative_Duration"]
        / (df["Administrative"] + 1)
    )

    df["Info_Duration_Per_Page"] = (
        df["Informational_Duration"]
        / (df["Informational"] + 1)
    )

    df["ProductRelated_Duration_Per_Page"] = (
        df["ProductRelated_Duration"]
        / (df["ProductRelated"] + 1)
    )

    df["Total_Pages_Visited"] = (
        df["Administrative"]
        + df["Informational"]
        + df["ProductRelated"]
    )

    df["Total_Duration"] = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )

    df["ProductRelated_Page_Share"] = (
        df["ProductRelated"]
        / (df["Total_Pages_Visited"] + 1)
    )

    df["Visited_Informational"] = (
        df["Informational"] > 0
    ).astype(int)

    df["Visited_Administrative"] = (
        df["Administrative"] > 0
    ).astype(int)

    df["Has_PageValue"] = (
        df["PageValues"] > 0
    ).astype(int)

    # ------------------------------------------------------
    # MATCHES preprocess.py EXACTLY
    # ------------------------------------------------------

    df["Engagement_Score"] = (
        df["PageValues"]
        + df["ProductRelated_Duration"]
        - (df["BounceRates"] * 1000)
    )

    # ------------------------------------------------------
    # COLUMN ALIGNMENT
    # ------------------------------------------------------

    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    return df


# ==========================================================
# PREDICTION
# ==========================================================

def predict_customer(data: dict):

    X = prepare_features(data)

    probability = model.predict_proba(X)[0][1]

    prediction = int(probability >= THRESHOLD)

    return {
        "purchase_probability": round(float(probability), 4),
        "threshold": round(float(THRESHOLD), 2),
        "prediction": prediction,
        "message": (
            "Customer WILL Purchase"
            if prediction == 1
            else "Customer will NOT Purchase"
        ),
    }


# ==========================================================
# SAMPLE TEST
# ==========================================================

if __name__ == "__main__":

    sample_customer = {
        "Administrative": 2,
        "Administrative_Duration": 45.0,
        "Informational": 1,
        "Informational_Duration": 15.0,
        "ProductRelated": 35,
        "ProductRelated_Duration": 950.0,
        "BounceRates": 0.01,
        "ExitRates": 0.03,
        "PageValues": 25.0,
        "SpecialDay": 0.0,
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "Weekend": False,
        "Month": "Nov",
        "VisitorType": "Returning_Visitor",
    }

    result = predict_customer(sample_customer)

    print("\nPrediction Result")
    print("-" * 40)
    print(
        f"Purchase Probability : "
        f"{result['purchase_probability']:.4f}"
    )
    print(
        f"Threshold            : "
        f"{result['threshold']:.2f}"
    )
    print(
        f"Prediction           : "
        f"{result['message']}"
    )