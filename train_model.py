# ============================================================
# train_model.py
# RUN THIS FIRST — trains the Random Forest and saves:
#   - model.pkl         (the trained classifier)
#   - encoder.pkl       (the column encoder for new data)
#   - feature_names.pkl (list of feature columns after encoding)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# ── 1. Load Dataset ─────────────────────────────────────────
print("=" * 55)
print("  Social Media Addiction — Model Training")
print("=" * 55)

csv_path = "Student_Social_Media_Addiction.csv"

if not os.path.exists(csv_path):
    print(f"\n[ERROR] File not found: {csv_path}")
    print("Make sure the CSV file is in the same folder as this script.")
    exit(1)

df = pd.read_csv(csv_path)
print(f"\n[OK] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Create Target Variable ────────────────────────────────
df['Addicted'] = (df['Addicted_Score'] >= 7).astype(int)
print(f"\n[OK] Target variable created (threshold: Addicted_Score >= 7)")
print(f"     Addicted (1): {df['Addicted'].sum()}  |  Not Addicted (0): {(df['Addicted']==0).sum()}")

# ── 3. Drop Unnecessary Columns ─────────────────────────────
df.drop(['Student_ID', 'Addicted_Score'], axis=1, inplace=True)

# ── 4. Handle Missing Values ─────────────────────────────────
missing = df.isnull().sum().sum()
print(f"\n[OK] Missing values: {missing} (no imputation needed)")

# ── 5. Save list of columns BEFORE encoding ──────────────────
#       We need this to reconstruct input for new predictions
categorical_cols = df.select_dtypes(include='object').columns.tolist()
print(f"\n[OK] Categorical columns to encode: {categorical_cols}")

# ── 6. One-Hot Encode ────────────────────────────────────────
df_encoded = pd.get_dummies(df, drop_first=True)
print(f"\n[OK] After encoding: {df_encoded.shape[1]} features (including target)")

# ── 7. Features and Target ───────────────────────────────────
X = df_encoded.drop('Addicted', axis=1)
y = df_encoded['Addicted']

feature_names = list(X.columns)
print(f"\n[OK] Feature count: {len(feature_names)}")

# ── 8. Train / Test Split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"\n[OK] Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

# ── 9. Train Random Forest ───────────────────────────────────
print("\n[..] Training Random Forest (200 trees)...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)
print("[OK] Training complete!")

# ── 10. Evaluate ─────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n{'='*55}")
print(f"  MODEL ACCURACY: {acc * 100:.2f}%")
print(f"{'='*55}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Addicted', 'Addicted']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ── 11. Save Everything ──────────────────────────────────────
joblib.dump(model, 'model.pkl')
joblib.dump(feature_names, 'feature_names.pkl')

# Also save the unique values seen during training for each categorical col
# So Flask can reconstruct the same encoding for new inputs
training_categories = {}
df_original = pd.read_csv(csv_path)
for col in categorical_cols:
    training_categories[col] = sorted(df_original[col].dropna().unique().tolist())

joblib.dump(training_categories, 'training_categories.pkl')

print("\n[SAVED] model.pkl")
print("[SAVED] feature_names.pkl")
print("[SAVED] training_categories.pkl")
print("\n[DONE] Now run:  python app.py")
print("       Then open: http://127.0.0.1:5000\n")
