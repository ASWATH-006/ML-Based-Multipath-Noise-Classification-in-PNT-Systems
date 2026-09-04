# ==============================================================
# Machine Learning Based LOS/NLOS Noise Classification
# for Reliable GNSS-PNT Systems
#
# Model: Random Forest Classifier
# Language: Python
# ==============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)
import joblib


# ==============================================================
# 1. SETTINGS
# ==============================================================

DATASET_FILE = "gnss_dataset.csv"
MODEL_FILE = "gnss_los_nlos_model.pkl"

RANDOM_STATE = 42


# ==============================================================
# 2. LOAD DATASET
# ==============================================================

print("=" * 70)
print("GNSS LOS/NLOS MACHINE LEARNING CLASSIFICATION")
print("=" * 70)

if not os.path.exists(DATASET_FILE):
    print(f"\nERROR: Dataset not found: {DATASET_FILE}")
    print("Place your CSV file in the same folder as this program.")
    exit()

df = pd.read_csv(DATASET_FILE)

print("\nDataset loaded successfully.")
print("Number of samples:", len(df))
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five samples:")
print(df.head())


# ==============================================================
# 3. CLEAN COLUMN NAMES
# ==============================================================

df.columns = df.columns.str.strip()

# Convert label to uppercase
if "Label" not in df.columns:
    print("\nERROR: 'Label' column not found.")
    print("Your dataset must contain a LOS/NLOS label.")
    exit()

df["Label"] = df["Label"].astype(str).str.upper().str.strip()


# ==============================================================
# 4. CHECK CLASS DISTRIBUTION
# ==============================================================

print("\nClass distribution:")
print(df["Label"].value_counts())

# Keep only LOS and NLOS
df = df[df["Label"].isin(["LOS", "NLOS"])].copy()

if len(df) == 0:
    print("\nERROR: No LOS/NLOS samples found.")
    exit()


# ==============================================================
# 5. SELECT FEATURES
# ==============================================================

possible_features = [
    "CNO",
    "Elevation",
    "Azimuth",
    "Pseudorange",
    "Doppler",
    "Residual",
    "Multipath"
]

features = [f for f in possible_features if f in df.columns]

if len(features) < 2:
    print("\nERROR: Not enough recognized feature columns.")
    print("Expected columns include:")
    print(possible_features)
    exit()

print("\nFeatures used for ML:")
print(features)


# ==============================================================
# 6. PREPARE INPUT AND OUTPUT
# ==============================================================

X = df[features].copy()
y = df["Label"].copy()

# Convert all features to numeric
for column in features:
    X[column] = pd.to_numeric(X[column], errors="coerce")

# Replace infinite values
X.replace([np.inf, -np.inf], np.nan, inplace=True)

# Fill missing values using median
X.fillna(X.median(), inplace=True)

# Convert labels:
# LOS  = 0
# NLOS = 1

y = y.map({
    "LOS": 0,
    "NLOS": 1
})

# Remove any remaining invalid rows
valid = y.notna()

X = X.loc[valid]
y = y.loc[valid].astype(int)


# ==============================================================
# 7. TRAIN / TEST SPLIT
# ==============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ==============================================================
# 8. FEATURE SCALING
# ==============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==============================================================
# 9. RANDOM FOREST MODEL
# ==============================================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

print("Training completed.")


# ==============================================================
# 10. PREDICTION
# ==============================================================

y_pred = model.predict(X_test_scaled)

# Probability of NLOS
y_probability = model.predict_proba(X_test_scaled)[:, 1]


# ==============================================================
# 11. PERFORMANCE METRICS
# ==============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

auc = roc_auc_score(y_test, y_probability)


print("\n" + "=" * 70)
print("MODEL PERFORMANCE")
print("=" * 70)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {auc:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["LOS", "NLOS"],
        zero_division=0
    )
)


# ==============================================================
# 12. CONFUSION MATRIX
# ==============================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["LOS", "NLOS"]
)

disp.plot()
plt.title("GNSS LOS/NLOS Classification")
plt.tight_layout()
plt.show()


# ==============================================================
# 13. FEATURE IMPORTANCE
# ==============================================================

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)


plt.figure(figsize=(9, 5))

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("GNSS Feature")
plt.ylabel("Importance")
plt.title("Feature Importance for LOS/NLOS Classification")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# ==============================================================
# 14. NLOS PROBABILITY DISTRIBUTION
# ==============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    y_probability[y_test.values == 0],
    bins=20,
    alpha=0.7,
    label="Actual LOS"
)

plt.hist(
    y_probability[y_test.values == 1],
    bins=20,
    alpha=0.7,
    label="Actual NLOS"
)

plt.xlabel("Predicted Probability of NLOS")
plt.ylabel("Number of Measurements")
plt.title("NLOS Probability Distribution")
plt.legend()

plt.tight_layout()
plt.show()


# ==============================================================
# 15. SAVE PREDICTIONS
# ==============================================================

results = X_test.copy()

results["Actual_Label"] = np.where(
    y_test == 0,
    "LOS",
    "NLOS"
)

results["Predicted_Label"] = np.where(
    y_pred == 0,
    "LOS",
    "NLOS"
)

results["NLOS_Probability"] = y_probability

results.to_csv(
    "gnss_classification_results.csv",
    index=False
)

print("\nClassification results saved to:")
print("gnss_classification_results.csv")


# ==============================================================
# 16. NLOS FILTERING
# ==============================================================

# Measurements classified as LOS are retained.
# NLOS measurements are rejected.

los_mask = y_pred == 0

X_test_los = X_test[los_mask]

print("\n" + "=" * 70)
print("NLOS FILTERING")
print("=" * 70)

print("Original measurements :", len(X_test))
print("Detected LOS          :", len(X_test_los))
print("Detected NLOS         :", np.sum(~los_mask))

percentage_removed = (
    np.sum(~los_mask) / len(X_test)
) * 100

print(f"NLOS measurements removed: {percentage_removed:.2f}%")


# ==============================================================
# 17. RELIABILITY WEIGHTING
# ==============================================================

# Instead of completely rejecting NLOS measurements,
# reliability weights can be assigned.

# High LOS probability -> high weight
# High NLOS probability -> low weight

los_probability = 1.0 - y_probability

weights = np.clip(
    los_probability,
    0.05,
    1.0
)

results["LOS_Probability"] = los_probability
results["Reliability_Weight"] = weights

results.to_csv(
    "gnss_weighted_measurements.csv",
    index=False
)

print("\nWeighted measurements saved to:")
print("gnss_weighted_measurements.csv")


# ==============================================================
# 18. SAVE MODEL
# ==============================================================

model_package = {
    "model": model,
    "scaler": scaler,
    "features": features
}

joblib.dump(
    model_package,
    MODEL_FILE
)

print("\nTrained model saved as:")
print(MODEL_FILE)


# ==============================================================
# 19. TEST WITH A NEW GNSS MEASUREMENT
# ==============================================================

print("\n" + "=" * 70)
print("EXAMPLE: CLASSIFY NEW GNSS MEASUREMENT")
print("=" * 70)

# Create example using median feature values
new_measurement = X.median().to_frame().T

new_measurement_scaled = scaler.transform(
    new_measurement[features]
)

prediction = model.predict(
    new_measurement_scaled
)[0]

probability = model.predict_proba(
    new_measurement_scaled
)[0]

if prediction == 0:
    predicted_label = "LOS"
else:
    predicted_label = "NLOS"

print("\nExample GNSS measurement:")
print(new_measurement)

print("\nPredicted class:", predicted_label)

print(f"LOS probability : {probability[0]:.4f}")
print(f"NLOS probability: {probability[1]:.4f}")


# ==============================================================
# 20. END
# ==============================================================

print("\n" + "=" * 70)
print("PROJECT COMPLETED")
print("=" * 70)
