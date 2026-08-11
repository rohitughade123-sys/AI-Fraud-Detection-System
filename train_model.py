import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    IsolationForest
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier


print("\n==========================================")
print("🚀 FINAL FRAUD MODEL TRAINING")
print("==========================================\n")


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("fraud_dataset.csv")

print("✅ Dataset loaded")
print(f"Rows    : {len(df)}")
print(f"Columns : {len(df.columns)}")


# ============================================================
# 2. FEATURES / TARGET
# ============================================================

X = df.drop("Is_Fraudulent", axis=1)
y = df["Is_Fraudulent"]


# ============================================================
# 3. FEATURE TYPES
# ============================================================

categorical_features = [
    "Location",
    "Payment_Method",
    "Transaction_Frequency",
    "Device_Status"
]

numeric_features = [
    "Transaction_Amount",
    "Average_Transaction_Amount",
    "Time_Since_Last_Transaction",
    "Deviation_From_Avg",
    "Hour",
    "Day",
    "Weekend",
    "Amount_Ratio"
]


# ============================================================
# 4. PREPROCESSOR
# ============================================================

print("\n🔄 Creating preprocessing pipeline...")

preprocessor = ColumnTransformer(

    transformers=[

        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),

        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )

    ]

)


# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

X_train_raw, X_test_raw, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


print("\n📚 Train samples:", len(X_train_raw))
print("🧪 Test samples :", len(X_test_raw))


# ============================================================
# 6. FIT PREPROCESSOR ONLY ON TRAINING DATA
# ============================================================

print("\n⚙️ Fitting preprocessor...")

X_train = preprocessor.fit_transform(X_train_raw)

X_test = preprocessor.transform(X_test_raw)


print(
    "✅ Preprocessing complete"
)

print(
    "Processed features:",
    X_train.shape[1]
)


# ============================================================
# 7. ISOLATION FOREST
# ============================================================

print("\n🔍 Training Isolation Forest...")

iso = IsolationForest(

    n_estimators=200,

    contamination=0.20,

    random_state=42

)

iso.fit(X_train)


train_anomaly = -iso.decision_function(X_train)

test_anomaly = -iso.decision_function(X_test)


# Add anomaly score

X_train_final = np.column_stack(
    (
        X_train,
        train_anomaly
    )
)

X_test_final = np.column_stack(
    (
        X_test,
        test_anomaly
    )
)


print("✅ Isolation Forest trained")


# ============================================================
# 8. RANDOM FOREST
# ============================================================

print("\n🌲 Training Random Forest...")

rf = RandomForestClassifier(

    n_estimators=400,

    max_depth=15,

    class_weight={
        0: 1,
        1: 3
    },

    random_state=42,

    n_jobs=-1

)

rf.fit(
    X_train_final,
    y_train
)

print("✅ Random Forest trained")


# ============================================================
# 9. GRADIENT BOOSTING
# ============================================================

print("\n⚡ Training Gradient Boosting...")

gb = GradientBoostingClassifier(

    n_estimators=200,

    learning_rate=0.05,

    max_depth=3,

    random_state=42

)

gb.fit(
    X_train_final,
    y_train
)

print("✅ Gradient Boosting trained")


# ============================================================
# 10. XGBOOST
# ============================================================

print("\n🚀 Training XGBoost...")

xgb = XGBClassifier(

    n_estimators=300,

    learning_rate=0.05,

    max_depth=5,

    subsample=0.9,

    colsample_bytree=0.9,

    eval_metric="logloss",

    random_state=42,

    n_jobs=-1

)

xgb.fit(
    X_train_final,
    y_train
)

print("✅ XGBoost trained")


# ============================================================
# 11. MODEL PROBABILITIES
# ============================================================

print("\n🧠 Generating model predictions...")

rf_prob = rf.predict_proba(
    X_test_final
)[:, 1]

gb_prob = gb.predict_proba(
    X_test_final
)[:, 1]

xgb_prob = xgb.predict_proba(
    X_test_final
)[:, 1]


# ============================================================
# 12. WEIGHTED ENSEMBLE
# ============================================================

ensemble_prob = (

    0.40 * rf_prob

    + 0.30 * gb_prob

    + 0.30 * xgb_prob

)


# ============================================================
# 13. FINAL PREDICTION
# ============================================================

predictions = (
    ensemble_prob >= 0.50
).astype(int)


# ============================================================
# 14. METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)


print("\n==========================================")
print("📊 FINAL ENSEMBLE PERFORMANCE")
print("==========================================")

print(
    f"Accuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1 Score  : {f1 * 100:.2f}%"
)


# ============================================================
# 15. CLASSIFICATION REPORT
# ============================================================

print("\n==========================================")
print("📋 CLASSIFICATION REPORT")
print("==========================================\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Normal",
            "Fraud"
        ],
        zero_division=0
    )
)


# ============================================================
# 16. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    predictions
)

plt.figure(
    figsize=(6, 5)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Normal",
        "Fraud"
    ],
    yticklabels=[
        "Normal",
        "Fraud"
    ]
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title(
    "Fraud Detection Confusion Matrix"
)

plt.tight_layout()

plt.show()


# ============================================================
# 17. INDIVIDUAL MODEL PERFORMANCE
# ============================================================

rf_pred = (
    rf_prob >= 0.50
).astype(int)

gb_pred = (
    gb_prob >= 0.50
).astype(int)

xgb_pred = (
    xgb_prob >= 0.50
).astype(int)


print("\n==========================================")
print("🤖 INDIVIDUAL MODEL ACCURACY")
print("==========================================")

print(
    f"Random Forest : "
    f"{accuracy_score(y_test, rf_pred) * 100:.2f}%"
)

print(
    f"Gradient Boost: "
    f"{accuracy_score(y_test, gb_pred) * 100:.2f}%"
)

print(
    f"XGBoost       : "
    f"{accuracy_score(y_test, xgb_pred) * 100:.2f}%"
)

print(
    f"Ensemble      : "
    f"{accuracy * 100:.2f}%"
)


# ============================================================
# 18. SAVE EVERYTHING
# ============================================================

print("\n==========================================")
print("💾 SAVING MODELS")
print("==========================================\n")


joblib.dump(
    rf,
    "rf_model.pkl"
)

print("✅ rf_model.pkl")


joblib.dump(
    gb,
    "gb_model.pkl"
)

print("✅ gb_model.pkl")


joblib.dump(
    xgb,
    "xgb_model.pkl"
)

print("✅ xgb_model.pkl")


joblib.dump(
    iso,
    "iso_model.pkl"
)

print("✅ iso_model.pkl")


joblib.dump(
    preprocessor,
    "preprocessor.pkl"
)

print("✅ preprocessor.pkl")


# ============================================================
# 19. VERIFY FILES
# ============================================================

print("\n==========================================")
print("🔎 VERIFYING SAVED FILES")
print("==========================================")

required_files = [
    "rf_model.pkl",
    "gb_model.pkl",
    "xgb_model.pkl",
    "iso_model.pkl",
    "preprocessor.pkl"
]

all_saved = True

for file in required_files:

    if os.path.exists(file):

        print(f"✓ {file}")

    else:

        print(f"❌ {file} NOT FOUND")

        all_saved = False


# ============================================================
# 20. FINAL STATUS
# ============================================================

print("\n==========================================")

if all_saved:

    print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("🎉 ALL MODEL FILES ARE READY!")

else:

    print("⚠️ SOME MODEL FILES ARE MISSING.")

print("==========================================\n")