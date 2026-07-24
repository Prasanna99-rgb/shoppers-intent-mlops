import os
import warnings
import pandas as pd

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

warnings.filterwarnings("ignore")

# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "monitoring",
    "reports"
)

os.makedirs(REPORT_DIR, exist_ok=True)

REFERENCE_DATA = os.path.join(
    PROCESSED_DIR,
    "X_train_fe.csv"
)

CURRENT_DATA = os.path.join(
    PROCESSED_DIR,
    "X_test_fe.csv"
)

OUTPUT_HTML = os.path.join(
    REPORT_DIR,
    "data_drift_report.html"
)

# ==========================================================
# LOAD DATA
# ==========================================================

print("=" * 60)
print("SHOPPERS DATA DRIFT MONITORING")
print("=" * 60)

reference_df = pd.read_csv(REFERENCE_DATA)
current_df = pd.read_csv(CURRENT_DATA)

print(f"Reference Shape : {reference_df.shape}")
print(f"Current Shape   : {current_df.shape}")

# ==========================================================
# CREATE REPORT
# ==========================================================

report = Report(
    metrics=[
        DataDriftPreset()
    ]
)

# ==========================================================
# RUN REPORT
# ==========================================================

print("\nRunning Drift Analysis...\n")

report.run(
    reference_data=reference_df,
    current_data=current_df
)

# ==========================================================
# SAVE REPORT
# ==========================================================

report.save_html(OUTPUT_HTML)

print("=" * 60)
print("Drift Report Generated Successfully")
print("=" * 60)

print(f"\nReport Saved At:\n{OUTPUT_HTML}")