import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# SPPU AI STUDENT EARLY-WARNING MODEL
# ============================================================

print("=" * 60)
print("SPPU AI STUDENT EARLY-WARNING MODEL")
print("=" * 60)

# ============================================================
# 1. SETTINGS
# ============================================================

DATA_PATH = "data/sppu_dropout_data.csv"

MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATASET
# ============================================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATA_PATH}\n\n"
        "Make sure sppu_dropout_data.csv is inside the data folder."
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

# ============================================================
# 3. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Gender",
    "Course",
    "Fees_Status",
    "Age",
    "Sem1_SGPA",
    "Sem2_SGPA",
    "Sem1_Percentage",
    "Sem2_Percentage",
    "Sem1_Attendance",
    "Sem2_Attendance",
    "Sem1_Backlogs",
    "Sem2_Backlogs",
    "Sem1_Subjects_Passed",
    "Sem2_Subjects_Passed",
    "Sem1_Total_Subjects",
    "Sem2_Total_Subjects",
    "Previous_Backlogs",
    "Target"
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:

    print("\nERROR: Missing columns:")

    for column in missing:
        print(" -", column)

    raise ValueError(
        "\nDataset does not contain the required SPPU columns."
    )

# ============================================================
# 4. CLEAN DATA
# ============================================================

df = df.copy()

# Remove Student_ID if it exists.
# Student ID should NOT be used by the AI model.
if "Student_ID" in df.columns:
    df = df.drop(columns=["Student_ID"])

# Remove empty rows
df = df.dropna()

print("\nClean Dataset Shape:")
print(df.shape)

# ============================================================
# 5. TARGET
# ============================================================

print("\nOriginal Target Distribution:")
print(df["Target"].value_counts())

# Target:
# 0 = Continuing
# 1 = At Risk

target_encoder = LabelEncoder()

df["Target"] = target_encoder.fit_transform(
    df["Target"]
)

print("\nTarget Classes:")
print(target_encoder.classes_)

# ============================================================
# 6. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["Target"])
y = df["Target"]

# ============================================================
# 7. ENCODE CATEGORICAL FEATURES
# ============================================================

categorical_columns = [
    "Gender",
    "Course",
    "Fees_Status"
]

encoders = {}

for column in categorical_columns:

    encoder = LabelEncoder()

    X[column] = encoder.fit_transform(
        X[column].astype(str)
    )

    encoders[column] = encoder

print("\nCategorical Features:")
print(categorical_columns)

# ============================================================
# 8. SAVE FEATURE NAMES
# ============================================================

feature_names = X.columns.tolist()

print("\nNumber of Features:")
print(len(feature_names))

print("\nFeatures:")
for feature in feature_names:
    print(" -", feature)

# ============================================================
# 9. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:")
print(len(X_train))

print("Testing Samples:")
print(len(X_test))

# ============================================================
# 10. RANDOM FOREST
# ============================================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)

print("Model training completed.")

# ============================================================
# 11. PREDICTION
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# 12. MODEL PERFORMANCE
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=target_encoder.classes_
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({

    "Feature":
        feature_names,

    "Importance":
        model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n" + "=" * 60)
print("TOP SPPU DROPOUT RISK FACTORS")
print("=" * 60)

print(
    importance
    .head(15)
    .to_string(index=False)
)

# ============================================================
# 14. FEATURE IMPORTANCE CHART
# ============================================================

top_features = (
    importance
    .head(10)
    .sort_values(
        by="Importance"
    )
)

plt.figure(
    figsize=(10, 6)
)

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Top Factors Influencing Student Risk"
)

plt.tight_layout()

chart_path = os.path.join(
    MODEL_DIR,
    "feature_importance.png"
)

plt.savefig(
    chart_path,
    dpi=150
)

plt.close()

print(
    "\nFeature importance chart saved:"
)

print(chart_path)

# ============================================================
# 15. SAVE MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "dropout_model.pkl"
)

feature_path = os.path.join(
    MODEL_DIR,
    "feature_names.pkl"
)

encoder_path = os.path.join(
    MODEL_DIR,
    "encoders.pkl"
)

target_encoder_path = os.path.join(
    MODEL_DIR,
    "target_encoder.pkl"
)

model_info_path = os.path.join(
    MODEL_DIR,
    "model_info.pkl"
)

joblib.dump(
    model,
    model_path
)

joblib.dump(
    feature_names,
    feature_path
)

joblib.dump(
    encoders,
    encoder_path
)

joblib.dump(
    target_encoder,
    target_encoder_path
)

# ============================================================
# 16. MODEL INFORMATION
# ============================================================

model_info = {

    "model":
        "Random Forest Classifier",

    "n_estimators":
        300,

    "accuracy":
        float(accuracy),

    "features":
        feature_names,

    "target_classes":
        target_encoder.classes_.tolist(),

    "dataset_rows":
        int(len(df)),

    "training_rows":
        int(len(X_train)),

    "testing_rows":
        int(len(X_test)),

    "note":
        "Synthetic/demo SPPU-format dataset. "
        "Predictions are for demonstration and "
        "early-warning system development."
}

joblib.dump(
    model_info,
    model_info_path
)

# ============================================================
# 17. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("\nFiles created:")

print("✓", model_path)
print("✓", feature_path)
print("✓", encoder_path)
print("✓", target_encoder_path)
print("✓", model_info_path)
print("✓", chart_path)

print("\nSPPU AI model is ready for FastAPI.")

print("\nIMPORTANT:")
print(
    "This model uses synthetic/demo SPPU-format data."
)

print("=" * 60)