# ============================================================
#  ROAD ACCIDENT ANALYSIS - Step 3: ML Severity Predictor
#  Place this file in: road_accident_project/notebooks/
#  Run with: python 03_ML_model.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)


os.makedirs("../visuals", exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150})

# ============================================================
# 1. LOAD & PREPARE DATA
# ============================================================
df = pd.read_csv("../data/indian_roads_dataset.csv")
print("=" * 55)
print("ML MODEL — ACCIDENT SEVERITY PREDICTION")
print("=" * 55)

# Select features
features = ["hour", "is_weekend", "is_peak_hour", "lanes",
            "traffic_signal", "temperature", "risk_score",
            "road_type", "weather", "visibility",
            "traffic_density", "cause", "state"]
target = "accident_severity"

df_ml = df[features + [target]].dropna()
print(f"Records after dropping nulls: {len(df_ml):,}")

# Encode categorical columns
le_dict = {}
cat_cols = ["road_type", "weather", "visibility", "traffic_density", "cause", "state"]
for col in cat_cols:
    le = LabelEncoder()
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))
    le_dict[col] = le

# Encode target
le_target = LabelEncoder()
df_ml[target] = le_target.fit_transform(df_ml[target])
class_names = le_target.classes_          # ['fatal', 'major', 'minor']
print(f"Classes: {list(class_names)}")

X = df_ml[features]
y = df_ml[target]

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train):,}  |  Test size: {len(X_test):,}")

# ============================================================
# 2. TRAIN 3 MODELS & COMPARE
# ============================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=12,
                                                   random_state=42, n_jobs=-1),
}

print("\n--- Training models ---")
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "pred": y_pred, "accuracy": acc}
    print(f"  {name:<25} Accuracy: {acc*100:.2f}%")

best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
best_pred  = results[best_name]["pred"]
print(f"\n✅ Best model: {best_name}  ({results[best_name]['accuracy']*100:.2f}%)")

# ============================================================
# CHART 9 — Model Comparison Bar Chart
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
names = list(results.keys())
accs  = [results[n]["accuracy"] * 100 for n in names]
colors = ["#90caf9", "#90caf9", "#1565c0"]   # highlight best
bars = ax.bar(names, accs, color=colors, edgecolor="white", width=0.5)
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{acc:.2f}%", ha="center", fontweight="bold", fontsize=11)
ax.set_ylim(0, 100)
ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Accuracy (%)")
ax.set_xlabel("Model")
plt.tight_layout()
plt.savefig("../visuals/09_model_comparison.png")
plt.show()
print("\nSaved → visuals/09_model_comparison.png")

# ============================================================
# CHART 10 — Confusion Matrix (best model)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 6))
cm = confusion_matrix(y_test, best_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("../visuals/10_confusion_matrix.png")
plt.show()
print("Saved → visuals/10_confusion_matrix.png")

# ============================================================
# CHART 11 — Feature Importance (Random Forest)
# ============================================================
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values()

fig, ax = plt.subplots(figsize=(9, 6))
colors_feat = ["#1565c0" if v >= importances.nlargest(3).min() else "#90caf9"
               for v in importances.values]
bars = ax.barh(importances.index, importances.values,
               color=colors_feat, edgecolor="white")
ax.set_title("Feature Importance — Random Forest\n(darker = top 3 features)",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("../visuals/11_feature_importance.png")
plt.show()
print("Saved → visuals/11_feature_importance.png")

# ============================================================
# CLASSIFICATION REPORT
# ============================================================
print(f"\n--- Classification Report ({best_name}) ---")
print(classification_report(y_test, best_pred, target_names=class_names))

# ============================================================
# 3. PREDICT ON A NEW SAMPLE
# ============================================================
print("--- Sample Prediction Demo ---")

# Build a sample: highway, foggy night, high traffic, over-speeding
sample = {
    "hour": 2,
    "is_weekend": 1,
    "is_peak_hour": 0,
    "lanes": 2,
    "traffic_signal": 0,
    "temperature": 18,
    "risk_score": 0.85,
    "road_type": "highway",
    "weather": "fog",
    "visibility": "low",
    "traffic_density": "high",
    "cause": "over-speeding",
    "state": "Maharashtra"
}

sample_df = pd.DataFrame([sample])
for col in cat_cols:
    if col in sample_df.columns:
        try:
            sample_df[col] = le_dict[col].transform(sample_df[col].astype(str))
        except ValueError:
            sample_df[col] = 0   # unseen label fallback

pred_encoded = best_model.predict(sample_df[features])[0]
pred_proba   = best_model.predict_proba(sample_df[features])[0]
pred_label   = le_target.inverse_transform([pred_encoded])[0]

print(f"\n  Scenario : Highway, 2 AM, fog, high traffic, over-speeding, Maharashtra")
print(f"  Predicted severity : {pred_label.upper()}")
print(f"  Confidence:")
for cls, prob in zip(class_names, pred_proba):
    bar = "█" * int(prob * 30)
    print(f"    {cls:<8} {prob*100:5.1f}%  {bar}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 55)
print("ML MODEL SUMMARY")
print("=" * 55)
for name, res in results.items():
    print(f"  {name:<25} {res['accuracy']*100:.2f}%")
top3 = importances.nlargest(3)
print(f"\n  Top 3 features driving predictions:")
for feat, score in top3.items():
    print(f"    {feat:<20} {score:.4f}")
print(f"\n  Best model  : {best_name}")
print(f"  Accuracy    : {results[best_name]['accuracy']*100:.2f}%")
print("\n3 charts saved to visuals/:")
print("  09_model_comparison.png")
print("  10_confusion_matrix.png")
print("  11_feature_importance.png")
print("\n✅ All 3 steps complete! Your project is ready.")
print("   Charts  → visuals/  (11 total)")
print("   Maps    → outputs/  (3 HTML files)")