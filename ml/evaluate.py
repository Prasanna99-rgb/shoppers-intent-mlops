import os
import json
from mlflow_tracker import (
    init_mlflow,
    log_final_model,
)
import joblib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    RandomizedSearchCV,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
    make_scorer,
)

from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
sns.set_style("whitegrid")

RANDOM_STATE = 42

print("=" * 60)
print("MODEL EVALUATION PIPELINE STARTED")
print("=" * 60)

init_mlflow()

os.makedirs("artifacts", exist_ok=True)


# -------------------------------------------------------
# Load processed datasets
# -------------------------------------------------------

print("\nLoading processed datasets...")

X_train = pd.read_csv("data/processed/X_train_fe.csv")
X_test = pd.read_csv("data/processed/X_test_fe.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

baseline_results = pd.read_csv(
    "data/processed/model_comparison_results.csv"
)

print(f"X_train Shape : {X_train.shape}")
print(f"X_test Shape  : {X_test.shape}")

print("\nBaseline Results")
print("-" * 60)
print(
    baseline_results.sort_values(
        "F1_Score",
        ascending=False,
    ).reset_index(drop=True)
)


# -------------------------------------------------------
# Cross Validation Setup
# -------------------------------------------------------

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE,
)

scoring = {
    "precision": make_scorer(precision_score),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}

neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()

scale_pos_weight = neg_count / pos_count


cv_configs = {

    "RandomForest_ClassWeight":
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),

    "XGBoost_ClassWeight":
        xgb.XGBClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            use_label_encoder=False,
            n_jobs=-1,
        ),

    "LightGBM_ClassWeight":
        lgb.LGBMClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
            verbose=-1,
        ),

    "RandomForest_SMOTE":
        ImbPipeline([
            (
                "smote",
                SMOTE(random_state=RANDOM_STATE),
            ),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]),

    "XGBoost_SMOTE":
        ImbPipeline([
            (
                "smote",
                SMOTE(random_state=RANDOM_STATE),
            ),
            (
                "clf",
                xgb.XGBClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    use_label_encoder=False,
                    n_jobs=-1,
                ),
            ),
        ]),

    "LightGBM_SMOTE":
        ImbPipeline([
            (
                "smote",
                SMOTE(random_state=RANDOM_STATE),
            ),
            (
                "clf",
                lgb.LGBMClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]),
}

print(f"\nConfigured {len(cv_configs)} models for Cross Validation.")

# -------------------------------------------------------
# 3-Fold Stratified Cross Validation
# -------------------------------------------------------

print("\nRunning Cross Validation...")

cv_summary = []

for name, estimator in cv_configs.items():

    print(f"Running 3-Fold CV : {name}")

    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    cv_summary.append({

        "Model": name,

        "CV_Precision_Mean":
            scores["test_precision"].mean(),

        "CV_Precision_Std":
            scores["test_precision"].std(),

        "CV_Recall_Mean":
            scores["test_recall"].mean(),

        "CV_Recall_Std":
            scores["test_recall"].std(),

        "CV_F1_Mean":
            scores["test_f1"].mean(),

        "CV_F1_Std":
            scores["test_f1"].std(),

        "CV_ROC_AUC_Mean":
            scores["test_roc_auc"].mean(),

        "CV_PR_AUC_Mean":
            scores["test_average_precision"].mean(),
    })


cv_results_df = (
    pd.DataFrame(cv_summary)
    .sort_values("CV_F1_Mean", ascending=False)
    .reset_index(drop=True)
)

print("\nCross Validation Results")
print("-" * 60)
print(cv_results_df)


plt.figure(figsize=(10, 6))

plt.barh(
    cv_results_df["Model"],
    cv_results_df["CV_F1_Mean"],
    xerr=cv_results_df["CV_F1_Std"],
    capsize=4,
)

plt.xlabel("Mean F1 Score")
plt.title("Cross Validated Model Comparison")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()


best_config_name = cv_results_df.iloc[0]["Model"]

print(f"\nBest Configuration : {best_config_name}")


# -------------------------------------------------------
# Hyperparameter Search Space
# -------------------------------------------------------

param_distributions = {

    "RandomForest": {

        "clf__n_estimators":
            [50, 100, 150, 200],

        "clf__max_depth":
            [None, 5, 10, 15, 20, 30],

        "clf__min_samples_split":
            [2, 5, 10],

        "clf__min_samples_leaf":
            [1, 2, 4],

        "clf__max_features":
            ["sqrt", "log2", None],
    },

    "XGBoost": {

        "clf__n_estimators":
            [50, 100, 150, 200],

        "clf__max_depth":
            [3, 4, 5, 6, 8, 10],

        "clf__learning_rate":
            [0.01, 0.03, 0.05, 0.1, 0.2],

        "clf__subsample":
            [0.6, 0.8, 1.0],

        "clf__colsample_bytree":
            [0.6, 0.8, 1.0],

        "clf__min_child_weight":
            [1, 3, 5],
    },

    "LightGBM": {

        "clf__n_estimators":
            [50, 100, 150, 200],

        "clf__max_depth":
            [-1, 5, 10, 15, 20],

        "clf__learning_rate":
            [0.01, 0.03, 0.05, 0.1, 0.2],

        "clf__num_leaves":
            [15, 31, 63, 127],

        "clf__subsample":
            [0.6, 0.8, 1.0],

        "clf__colsample_bytree":
            [0.6, 0.8, 1.0],
    },
}


uses_smote = "SMOTE" in best_config_name


if "RandomForest" in best_config_name:

    base_clf = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=None if uses_smote else "balanced",
    )

    param_grid = param_distributions["RandomForest"]

elif "XGBoost" in best_config_name:

    base_clf = xgb.XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        use_label_encoder=False,
        n_jobs=-1,
        scale_pos_weight=1 if uses_smote else scale_pos_weight,
    )

    param_grid = param_distributions["XGBoost"]

else:

    base_clf = lgb.LGBMClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        class_weight=None if uses_smote else "balanced",
    )

    param_grid = param_distributions["LightGBM"]


if uses_smote:

    tuning_pipeline = ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", base_clf),
    ])

else:

    tuning_pipeline = ImbPipeline([
        ("clf", base_clf),
    ])


print("\nStarting RandomizedSearchCV...")

random_search = RandomizedSearchCV(
    estimator=tuning_pipeline,
    param_distributions=param_grid,
    n_iter=12,
    scoring="f1",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)

random_search.fit(X_train, y_train)

print(f"\nBest CV F1 Score : {random_search.best_score_:.4f}")

print("\nBest Parameters")

for k, v in random_search.best_params_.items():
    print(f"{k} : {v}")


# -------------------------------------------------------
# Compare Baseline vs Tuned Model
# -------------------------------------------------------

baseline_cv_f1 = cv_results_df.iloc[0]["CV_F1_Mean"]
tuned_cv_f1 = random_search.best_score_

comparison = pd.DataFrame({
    "Stage": [
        "Baseline (Default)",
        "Tuned (RandomizedSearchCV)",
    ],
    "CV_F1_Score": [
        baseline_cv_f1,
        tuned_cv_f1,
    ],
})

comparison["Improvement"] = comparison["CV_F1_Score"].diff()

print("\nBaseline vs Tuned")
print("-" * 60)
print(comparison)


# -------------------------------------------------------
# Final Evaluation
# -------------------------------------------------------

print("\nEvaluating Final Model...")

final_model = random_search.best_estimator_

y_pred_final = final_model.predict(X_test)
y_proba_final = final_model.predict_proba(X_test)[:, 1]

print("\nClassification Report")
print("-" * 60)

print(
    classification_report(
        y_test,
        y_pred_final,
        target_names=[
            "No Purchase",
            "Purchase",
        ],
    )
)

roc_auc = roc_auc_score(
    y_test,
    y_proba_final,
)

pr_auc = average_precision_score(
    y_test,
    y_proba_final,
)

print(f"ROC-AUC : {roc_auc:.4f}")
print(f"PR-AUC  : {pr_auc:.4f}")


fig, axes = plt.subplots(
    1,
    3,
    figsize=(20, 6),
)

# Confusion Matrix

cm = confusion_matrix(
    y_test,
    y_pred_final,
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Purchase",
        "Purchase",
    ],
).plot(
    ax=axes[0],
    colorbar=False,
)

axes[0].set_title("Confusion Matrix")

# ROC Curve

fpr, tpr, _ = roc_curve(
    y_test,
    y_proba_final,
)

axes[1].plot(
    fpr,
    tpr,
    label=f"AUC={roc_auc:.3f}",
)

axes[1].plot(
    [0, 1],
    [0, 1],
    "--",
)

axes[1].legend()

axes[1].set_title("ROC Curve")

# Precision Recall Curve

pr_precision, pr_recall, _ = precision_recall_curve(
    y_test,
    y_proba_final,
)

axes[2].plot(
    pr_recall,
    pr_precision,
    label=f"AP={pr_auc:.3f}",
)

axes[2].legend()

axes[2].set_title("Precision Recall Curve")

plt.tight_layout()

fig.savefig(
    "artifacts/model_evaluation.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# -------------------------------------------------------
# Decision Threshold Tuning
# -------------------------------------------------------

print("\nSearching Best Threshold...")

thresholds = np.arange(
    0.05,
    0.95,
    0.01,
)

threshold_results = []

for t in thresholds:

    pred = (
        y_proba_final >= t
    ).astype(int)

    threshold_results.append({

        "Threshold": t,

        "Precision":
            precision_score(
                y_test,
                pred,
                zero_division=0,
            ),

        "Recall":
            recall_score(
                y_test,
                pred,
                zero_division=0,
            ),

        "F1_Score":
            f1_score(
                y_test,
                pred,
                zero_division=0,
            ),
    })

threshold_df = pd.DataFrame(
    threshold_results,
)

best_threshold_row = threshold_df.loc[
    threshold_df["F1_Score"].idxmax()
]

print("\nBest Threshold")
print(best_threshold_row)

plt.figure(figsize=(10, 6))

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Precision"],
    label="Precision",
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Recall"],
    label="Recall",
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["F1_Score"],
    linewidth=2,
    label="F1 Score",
)

plt.axvline(
    best_threshold_row["Threshold"],
    linestyle="--",
    label=f"Best={best_threshold_row['Threshold']:.2f}",
)

plt.axvline(
    0.50,
    linestyle=":",
    label="Default=0.50",
)

plt.legend()

plt.tight_layout()
plt.show()


# -------------------------------------------------------
# Feature Importance
# -------------------------------------------------------

print("\nFeature Importance")

final_estimator = final_model.named_steps["clf"]

importance = pd.Series(
    final_estimator.feature_importances_,
    index=X_train.columns,
)

importance = (
    importance
    .sort_values(ascending=False)
    .head(15)
)

plt.figure(figsize=(9, 7))

importance.sort_values().plot(
    kind="barh",
)

plt.title(
    f"Top 15 Features ({best_config_name})"
)

plt.tight_layout()

plt.savefig(
    "artifacts/feature_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# -------------------------------------------------------
# Save Final Model
# -------------------------------------------------------

print("\nSaving Final Model...")

os.makedirs(
    "models",
    exist_ok=True,
)

joblib.dump(
    final_model,
    "models/final_tuned_model.pkl",
)

metadata = {

    "model_name":
        best_config_name,

    "best_params":
        random_search.best_params_,

    "cv_f1_score":
        float(tuned_cv_f1),

    "test_precision":
        float(
            precision_score(
                y_test,
                y_pred_final,
            )
        ),

    "test_recall":
        float(
            recall_score(
                y_test,
                y_pred_final,
            )
        ),

    "test_f1":
        float(
            f1_score(
                y_test,
                y_pred_final,
            )
        ),

    "test_roc_auc":
        float(roc_auc),

    "test_pr_auc":
        float(pr_auc),

    "best_f1_threshold":
        float(
            best_threshold_row["Threshold"]
        ),

    "feature_columns":
        X_train.columns.tolist(),
}

with open(
    "models/final_model_metadata.json",
    "w",
) as f:

    json.dump(
        metadata,
        f,
        indent=2,
    )

print("\nFinal model saved successfully.")

print("\nLogging final tuned model to MLflow...")

log_final_model(
    model=final_model,
    model_name=best_config_name,
    params=random_search.best_params_,
    metrics={
        "cv_f1_score": tuned_cv_f1,
        "test_precision": precision_score(y_test, y_pred_final),
        "test_recall": recall_score(y_test, y_pred_final),
        "test_f1": f1_score(y_test, y_pred_final),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "best_threshold": float(best_threshold_row["Threshold"]),
    },
)

print("=" * 60)
print("MODEL EVALUATION COMPLETED")
print("=" * 60)