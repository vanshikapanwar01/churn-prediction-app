import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# =====================================
# 2. LOAD DATA
# =====================================
df = pd.read_csv("churn.csv")
print("Dataset Loaded")
print(df.head())

# =====================================
# 3. DATA CLEANING
# =====================================
df.drop("customerID", axis=1, inplace=True)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
df.dropna(inplace=True)
print("\nAfter Cleaning:", df.shape)

# =====================================
# 4. ENCODING (BEST PRACTICE)
# =====================================
df = pd.get_dummies(df, drop_first=True)

# ✅ IMPORTANT: Save feature names BEFORE splitting
feature_names = df.drop("Churn_Yes", axis=1).columns.tolist()
print("\n📋 Feature Names:")
for i, name in enumerate(feature_names):
    print(f"  {i}: {name}")

# =====================================
# 5. SPLIT FEATURES & TARGET
# =====================================
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# =====================================
# 6. HANDLE CLASS IMBALANCE (SMOTE)
# =====================================
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)
print("\nAfter SMOTE:", X.shape)

# =====================================
# 7. TRAIN-TEST SPLIT
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================
# 8. FEATURE SCALING
# =====================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================
# 9. MODEL TRAINING (IMPROVED XGBOOST)
# =====================================
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=6,
    scale_pos_weight=2,   # IMPORTANT for churn
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
model.fit(X_train, y_train)
print("\nModel Trained Successfully!")

# ✅ IMPORTANT: Set feature names in model
model.get_booster().feature_names = feature_names

# =====================================
# 10. PREDICTION (WITH THRESHOLD TUNING)
# =====================================
y_pred_prob = model.predict_proba(X_test)[:, 1]
# Adjust threshold (important)
y_pred = (y_pred_prob > 0.4).astype(int)

# =====================================
# 11. EVALUATION
# =====================================
print("\n===== MODEL PERFORMANCE =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =====================================
# 12. FEATURE IMPORTANCE
# =====================================
importances = model.feature_importances_
plt.figure(figsize=(10, 6))
plt.barh(range(len(importances)), importances)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# =====================================
# 13. SAVE MODEL
# =====================================
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
print("\n✅ Model & Scaler Saved Successfully!")
print(f"📊 Total Features: {len(feature_names)}")

