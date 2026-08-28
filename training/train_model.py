import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# 1. LOAD DATASET
# =====================================================

df = pd.read_csv(
    "../data/dropout_data.csv",
    sep=";"
)

print("\n==============================")
print("DATASET INFORMATION")
print("==============================")

print("Total Students:", len(df))
print("Total Features:", len(df.columns))

print("\nOriginal Target Distribution:")
print(df["Target"].value_counts())

# =====================================================
# 2. CREATE BINARY TARGET
# =====================================================

# Dropout = 1
# Graduate / Enrolled = 0

df["dropout"] = (
    df["Target"] == "Dropout"
).astype(int)

print("\n==============================")
print("BINARY TARGET DISTRIBUTION")
print("==============================")

print(
    df["dropout"].value_counts()
)

print("\nTarget Mapping:")
print("0 = Graduate / Enrolled")
print("1 = Dropout")

# =====================================================
# 3. CREATE FEATURES AND TARGET
# =====================================================

# Remove original Target column
# Remove newly created dropout column

X = df.drop(
    columns=[
        "Target",
        "dropout"
    ]
)

y = df["dropout"]

print("\n==============================")
print("MODEL FEATURES")
print("==============================")

print(
    "Number of features:",
    len(X.columns)
)

print("\nFeature names:")

for i, feature in enumerate(
    X.columns,
    start=1
):

    print(
        f"{i}. {feature}"
    )

# =====================================================
# 4. TRAIN / TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)

print("\n==============================")
print("DATA SPLIT")
print("==============================")

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)

# =====================================================
# 5. TRAIN RANDOM FOREST MODEL
# =====================================================

print("\n==============================")
print("TRAINING MODEL")
print("==============================")

model = RandomForestClassifier(

    n_estimators=200,

    random_state=42,

    class_weight="balanced",

    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print(
    "Random Forest model trained successfully!"
)

# =====================================================
# 6. MODEL PREDICTION
# =====================================================

y_pred = model.predict(
    X_test
)

# =====================================================
# 7. MODEL PERFORMANCE
# =====================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(
    f"Accuracy: {accuracy:.4f}"
)

print(
    f"Accuracy Percentage: {accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,

        target_names=[
            "Not Dropout",
            "Dropout"
        ]
    )
)

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)

# =====================================================
# 8. CONFUSION MATRIX DETAILS
# =====================================================

print("\n==============================")
print("CONFUSION MATRIX DETAILS")
print("==============================")

print(
    "True Negatives:",
    cm[0][0]
)

print(
    "False Positives:",
    cm[0][1]
)

print(
    "False Negatives:",
    cm[1][0]
)

print(
    "True Positives:",
    cm[1][1]
)

# =====================================================
# 9. FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({

    "Feature":
        X.columns,

    "Importance":
        model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print("\n==============================")
print("TOP 15 DROPOUT RISK FACTORS")
print("==============================")

print(
    importance
    .head(15)
    .to_string(index=False)
)

# =====================================================
# 10. SAVE FEATURE IMPORTANCE
# =====================================================

importance.to_csv(
    "feature_importance.csv",
    index=False
)

print(
    "\nFeature importance data saved as:"
)

print(
    "feature_importance.csv"
)

# =====================================================
# 11. FEATURE IMPORTANCE CHART
# =====================================================

top_features = (

    importance
    .head(10)
    .sort_values(
        by="Importance"
    )
)

plt.figure(
    figsize=(12, 7)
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
    "Top Factors Influencing Dropout Prediction"
)

plt.tight_layout()

plt.savefig(
    "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Feature importance chart saved as:"
)

print(
    "feature_importance.png"
)

# =====================================================
# 12. CHECK MODEL CLASSES
# =====================================================

print("\n==============================")
print("MODEL CLASS MAPPING")
print("==============================")

print(
    "Model classes:",
    model.classes_
)

print(
    "Class 0 = Graduate / Enrolled"
)

print(
    "Class 1 = Dropout"
)

# =====================================================
# 13. CREATE MODEL DIRECTORY
# =====================================================

os.makedirs(
    "../model",
    exist_ok=True
)

# =====================================================
# 14. SAVE MODEL
# =====================================================

model_path = (
    "../model/dropout_model.pkl"
)

feature_path = (
    "../model/feature_names.pkl"
)

joblib.dump(
    model,
    model_path
)

joblib.dump(
    X.columns.tolist(),
    feature_path
)

# =====================================================
# 15. VERIFY SAVED MODEL
# =====================================================

print("\n==============================")
print("MODEL SAVING")
print("==============================")

print(
    "AI model saved successfully!"
)

print(
    "Model location:",
    model_path
)

print(
    "Feature names location:",
    feature_path
)

# =====================================================
# 16. FINAL SUMMARY
# =====================================================

print("\n==============================")
print("FINAL MODEL SUMMARY")
print("==============================")

print(
    "Students:",
    len(df)
)

print(
    "Features:",
    len(X.columns)
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print(
    "Classes:",
    model.classes_
)

print(
    "0 = Graduate / Enrolled"
)

print(
    "1 = Dropout"
)

print(
    "\nModel training completed successfully! 🎓"
)