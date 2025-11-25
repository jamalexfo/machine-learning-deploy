# ============================================
# 1. IMPORT LIBRARIES
# ============================================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
import pickle

# ============================================
# 2. CONTOH DATASET SINTETIK
# (Bisa diganti data asli Anda)
# ============================================
rng = np.random.default_rng(42)
n = 500

df = pd.DataFrame({
    "age": rng.normal(40, 12, n),
    "income": rng.normal(60000, 25000, n),
    "city": rng.choice(["A", "B", "C"], n),
    "gender": rng.choice(["M", "F"], n),
    "target": rng.integers(0, 2, n)
})

# Sisipkan Missing Values
df.loc[df.sample(frac=0.1).index, "income"] = np.nan
df.loc[df.sample(frac=0.05).index, "city"] = np.nan

X = df.drop(columns="target")
y = df["target"]

# ============================================
# 3. DEFINISIKAN KOLOM NUMERIK & KATEGORIK
# ============================================
num_cols = ["age", "income"]
cat_cols = ["city", "gender"]

# ============================================
# 4. PIPELINE PREPROCESSING
# ============================================
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, num_cols),
    ("cat", categorical_pipeline, cat_cols)
])

# ============================================
# 5. FULL PIPELINE: PREPROCESSING + RANDOM FOREST
# ============================================
model = Pipeline([
    ("preprocess", preprocessor),
    ("rf", RandomForestClassifier(n_estimators=300,
                                 max_depth=None,
                                 random_state=42))
])

# ============================================
# 6. TRAIN-TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ============================================
# 7. TRAIN MODEL
# ============================================
print("Training model...")
model.fit(X_train, y_train)

# ============================================
# 8. PREDIKSI
# ============================================
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# ============================================
# 9. PENGUKURAN VALIDASI
# ============================================
print("=== VALIDATION METRICS ===")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("AUC-ROC  :", roc_auc_score(y_test, y_proba))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

# ============================================
# 10. CROSS VALIDATION
# ============================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_score = cross_val_score(model, X, y,
                           cv=cv,
                           scoring="f1",
                           n_jobs=-1)

print("\n=== CROSS-VALIDATION (F1 SCORE) ===")
print("Mean F1 :", cv_score.mean())
print("Std F1  :", cv_score.std())

# ============================================
# 11. SAVE MODEL TO PICKLE
# ============================================
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✓ Model saved to model.pkl")
