"""
==============================================================
Model Training Pipeline
Online Shoppers Purchasing Intention Prediction
==============================================================

This script reproduces Notebook 04 (Model Training).

Workflow
--------
1. Load engineered train/test datasets.
2. Handle class imbalance:
      - Class Weighting
      - SMOTE
3. Train six baseline models:
      • RandomForest (Class Weight)
      • XGBoost (Class Weight)
      • LightGBM (Class Weight)
      • RandomForest (SMOTE)
      • XGBoost (SMOTE)
      • LightGBM (SMOTE)
4. Evaluate using:
      Precision
      Recall
      F1 Score
      ROC-AUC
      PR-AUC
5. Save trained models.
==============================================================
"""

import os
import warnings
import joblib
from mlflow_tracker import log_all_runs
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier

import xgboost as xgb
import lightgbm as lgb

from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
sns.set_style("whitegrid")

RANDOM_STATE = 42

print("=" * 60)
print("MODEL TRAINING PIPELINE STARTED")
print("=" * 60)


# ============================================================
# Load Feature Engineered Dataset
# ============================================================

print("\nLoading engineered datasets...")

X_train = pd.read_csv("data/processed/X_train_fe.csv")
X_test = pd.read_csv("data/processed/X_test_fe.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print(f"X_train Shape : {X_train.shape}")
print(f"X_test Shape  : {X_test.shape}")
print(f"Train Purchase Rate : {y_train.mean():.4f}")
print(f"Test Purchase Rate  : {y_test.mean():.4f}")


# ============================================================
# Calculate scale_pos_weight
# ============================================================

neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()

scale_pos_weight = neg_count / pos_count

print("\nClass Distribution")
print("----------------------------")
print(f"Negative Samples : {neg_count}")
print(f"Positive Samples : {pos_count}")
print(f"scale_pos_weight : {scale_pos_weight:.3f}")


# ============================================================
# SMOTE
# ============================================================

print("\nApplying SMOTE...")

smote = SMOTE(random_state=RANDOM_STATE)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train,
)

print("Original :", X_train.shape)
print("SMOTE    :", X_train_smote.shape)


# ============================================================
# Helper Function
# ============================================================

def train_and_evaluate(
    model,
    X_tr,
    y_tr,
    X_te,
    y_te,
    model_name,
):
    """
    Train model and evaluate on test data.
    """

    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)

    y_proba = model.predict_proba(X_te)[:, 1]

    results = {
        "Model": model_name,
        "Precision": precision_score(y_te, y_pred),
        "Recall": recall_score(y_te, y_pred),
        "F1_Score": f1_score(y_te, y_pred),
        "ROC_AUC": roc_auc_score(y_te, y_proba),
        "PR_AUC": average_precision_score(y_te, y_proba),
    }

    return (
        model,
        results,
        y_pred,
        y_proba,
    )


# ============================================================
# Containers
# ============================================================

trained_models = {}
all_results = []
predictions = {}

# ============================================================
# Train All Baseline Models
# ============================================================

print("\nTraining baseline models...")

# Dictionaries to store results
trained_models = {}
all_results = []
predictions = {}

# ============================================================
# Strategy A : Class Weighting
# Train on Original Imbalanced Dataset
# ============================================================

print("\nStrategy A : Class Weighting")

# ------------------------------------------------------------
# Random Forest (Class Weight)
# ------------------------------------------------------------

rf_cw = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
)

model, res, y_pred, y_proba = train_and_evaluate(
    rf_cw,
    X_train,
    y_train,
    X_test,
    y_test,
    "RandomForest_ClassWeight",
)

trained_models["RandomForest_ClassWeight"] = model
all_results.append(res)
predictions["RandomForest_ClassWeight"] = (y_pred, y_proba)

print("✓ RandomForest_ClassWeight trained")


# ------------------------------------------------------------
# XGBoost (Scale Pos Weight)
# ------------------------------------------------------------

xgb_cw = xgb.XGBClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    use_label_encoder=False,
    n_jobs=-1,
)

model, res, y_pred, y_proba = train_and_evaluate(
    xgb_cw,
    X_train,
    y_train,
    X_test,
    y_test,
    "XGBoost_ClassWeight",
)

trained_models["XGBoost_ClassWeight"] = model
all_results.append(res)
predictions["XGBoost_ClassWeight"] = (y_pred, y_proba)

print("✓ XGBoost_ClassWeight trained")


# ------------------------------------------------------------
# LightGBM (Class Weight)
# ------------------------------------------------------------

lgb_cw = lgb.LGBMClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
    verbose=-1,
)

model, res, y_pred, y_proba = train_and_evaluate(
    lgb_cw,
    X_train,
    y_train,
    X_test,
    y_test,
    "LightGBM_ClassWeight",
)

trained_models["LightGBM_ClassWeight"] = model
all_results.append(res)
predictions["LightGBM_ClassWeight"] = (y_pred, y_proba)

print("✓ LightGBM_ClassWeight trained")

print("\nStrategy A completed.")


# ============================================================
# Strategy B : SMOTE
# Train on Balanced Dataset
# ============================================================

print("\nStrategy B : SMOTE")

# ------------------------------------------------------------
# Random Forest (SMOTE)
# ------------------------------------------------------------

rf_smote = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model, res, y_pred, y_proba = train_and_evaluate(
    rf_smote,
    X_train_smote,
    y_train_smote,
    X_test,
    y_test,
    "RandomForest_SMOTE",
)

trained_models["RandomForest_SMOTE"] = model
all_results.append(res)
predictions["RandomForest_SMOTE"] = (y_pred, y_proba)

print("✓ RandomForest_SMOTE trained")


# ------------------------------------------------------------
# XGBoost (SMOTE)
# ------------------------------------------------------------

xgb_smote = xgb.XGBClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    use_label_encoder=False,
    n_jobs=-1,
)

model, res, y_pred, y_proba = train_and_evaluate(
    xgb_smote,
    X_train_smote,
    y_train_smote,
    X_test,
    y_test,
    "XGBoost_SMOTE",
)

trained_models["XGBoost_SMOTE"] = model
all_results.append(res)
predictions["XGBoost_SMOTE"] = (y_pred, y_proba)

print("✓ XGBoost_SMOTE trained")


# ------------------------------------------------------------
# LightGBM (SMOTE)
# ------------------------------------------------------------

lgb_smote = lgb.LGBMClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=-1,
)

model, res, y_pred, y_proba = train_and_evaluate(
    lgb_smote,
    X_train_smote,
    y_train_smote,
    X_test,
    y_test,
    "LightGBM_SMOTE",
)

trained_models["LightGBM_SMOTE"] = model
all_results.append(res)
predictions["LightGBM_SMOTE"] = (y_pred, y_proba)

print("✓ LightGBM_SMOTE trained")

print("\nStrategy B completed.")
print("\nAll 6 baseline models trained successfully.")

# ============================================================
# Model Comparison
# ============================================================

print("\nGenerating model comparison...")

results_df = (
    pd.DataFrame(all_results)
    .sort_values("F1_Score", ascending=False)
    .reset_index(drop=True)
)

print("\nBaseline Model Comparison")
print(results_df)


# ============================================================
# Performance Comparison Plots
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Precision / Recall / F1
results_melted = results_df.melt(
    id_vars="Model",
    value_vars=["Precision", "Recall", "F1_Score"],
    var_name="Metric",
    value_name="Score",
)

sns.barplot(
    data=results_melted,
    x="Model",
    y="Score",
    hue="Metric",
    ax=axes[0],
)

axes[0].set_title("Precision / Recall / F1 by Model")
axes[0].tick_params(axis="x", rotation=45)
axes[0].legend(loc="lower right")


# ROC-AUC / PR-AUC

results_melted2 = results_df.melt(
    id_vars="Model",
    value_vars=["ROC_AUC", "PR_AUC"],
    var_name="Metric",
    value_name="Score",
)

sns.barplot(
    data=results_melted2,
    x="Model",
    y="Score",
    hue="Metric",
    ax=axes[1],
)

axes[1].set_title("ROC-AUC / PR-AUC by Model")
axes[1].tick_params(axis="x", rotation=45)
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()


# ============================================================
# Confusion Matrices
# ============================================================

print("\nGenerating Confusion Matrices...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

for i, model_name in enumerate(trained_models.keys()):

    y_pred, _ = predictions[model_name]

    cm = confusion_matrix(
        y_test,
        y_pred,
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Purchase", "Purchase"],
    )

    disp.plot(
        ax=axes[i],
        cmap="Blues",
        colorbar=False,
    )

    axes[i].set_title(model_name)

plt.tight_layout()
plt.show()


# ============================================================
# ROC Curve & Precision-Recall Curve
# ============================================================

print("\nGenerating ROC & Precision-Recall Curves...")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for model_name in trained_models.keys():

    _, y_proba = predictions[model_name]

    # ROC Curve
    fpr, tpr, _ = roc_curve(
        y_test,
        y_proba,
    )

    axes[0].plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC={roc_auc_score(y_test, y_proba):.3f})",
    )

    # Precision Recall Curve
    precision, recall, _ = precision_recall_curve(
        y_test,
        y_proba,
    )

    axes[1].plot(
        recall,
        precision,
        label=f"{model_name} (AP={average_precision_score(y_test, y_proba):.3f})",
    )

axes[0].plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Guess",
)

axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves")
axes[0].legend(fontsize=8)

axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curves")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()

# ============================================================
# Feature Importance (Best Baseline Model)
# ============================================================

print("\nGenerating Feature Importance...")

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print(f"\nBest Baseline Model by F1 Score : {best_model_name}")

importances = pd.Series(
    best_model.feature_importances_,
    index=X_train.columns,
)

importances = (
    importances
    .sort_values(ascending=False)
    .head(15)
)

plt.figure(figsize=(9, 7))

importances.sort_values().plot(
    kind="barh",
    color="darkcyan",
)

plt.title(f"Top 15 Feature Importances - {best_model_name}")
plt.xlabel("Importance")

plt.tight_layout()
plt.show()

print("\nTop 15 Important Features")
print(importances)


# ============================================================
# Save All Trained Baseline Models
# ============================================================

print("\nSaving trained models...")

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

for name, model in trained_models.items():
    model_path = os.path.join("models", f"{name}.pkl")
    joblib.dump(model, model_path)
    print(f"✓ Saved: {model_path}")

results_path = os.path.join(
    "data",
    "processed",
    "model_comparison_results.csv",
)

results_df.to_csv(
    results_path,
    index=False,
)

print(f"\n✓ Saved: {results_path}")

# ============================================================
# Log Baseline Models to MLflow
# ============================================================

print("\nLogging baseline models to MLflow...")

mlflow_models = {}

for _, row in results_df.iterrows():

    model_name = row["Model"]

    metrics = {
        "Precision": row["Precision"],
        "Recall": row["Recall"],
        "F1_Score": row["F1_Score"],
        "ROC_AUC": row["ROC_AUC"],
        "PR_AUC": row["PR_AUC"],
    }

    mlflow_models[model_name] = (
        trained_models[model_name],
        metrics,
    )

log_all_runs(
    models=mlflow_models,
    best_model_name=best_model_name,
)

print("MLflow logging completed.")


# ============================================================
# Training Summary
# ============================================================

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED")
print("=" * 60)

print(f"\nTotal Models Trained : {len(trained_models)}")

print(f"\nBest Baseline Model : {results_df.iloc[0]['Model']}")
print(f"Precision : {results_df.iloc[0]['Precision']:.4f}")
print(f"Recall    : {results_df.iloc[0]['Recall']:.4f}")
print(f"F1 Score  : {results_df.iloc[0]['F1_Score']:.4f}")
print(f"ROC-AUC   : {results_df.iloc[0]['ROC_AUC']:.4f}")
print(f"PR-AUC    : {results_df.iloc[0]['PR_AUC']:.4f}")

print("\nGenerated Files:")
print("-----------------------------")

for file_name in sorted(os.listdir("models")):
    print(f"• models/{file_name}")

print("• data/processed/model_comparison_results.csv")

print("\nNext Step:")
print("Run tune_model.py (Notebook 05 conversion) for")
print("- Cross Validation")
print("- Hyperparameter Tuning")
print("- Final Model Selection")

print("\n" + "=" * 60)
print("TRAINING PIPELINE FINISHED SUCCESSFULLY")
print("=" * 60)