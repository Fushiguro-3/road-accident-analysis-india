# ============================================================
#  ROAD ACCIDENT ANALYSIS - Step 3b: Improved ML Model
#  Fixes class imbalance using class_weight balancing
#  Place in: road_accident_project/notebooks/
#  Run with: python 03b_ML_improved.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)

os.makedirs("../visuals", exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150})

# ============================================================
# 1. LOAD & PREPARE
# ============================================================
df = pd.read_csv("../data/indian_roads_dataset.csv")

features = ["hour", "is_weekend", "is_peak_hour", "lanes",
            "traffic_signal", "temperature", "risk_score",
            "road_type", "weather", "visibility",
            "traffic_density", "cause", "state"]
target = "accident_severity"

df_ml = df[features + [target]].dropna()

le_dict = {}
cat_cols = ["road_type", "weather", "visibility", "traffic_density", "cause", "state"]
for col in cat_cols:
    le = LabelEncoder()
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))
    le_dict[col] = le

le_target = LabelEncoder()
df_ml[target] = le_target.fit_transform(df_ml[target])
class_names = le_target.classes_

X = df_ml[features]
y = df_ml[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("=" * 55)
print("IMPROVED MODEL — CLASS BALANCE FIX")
print("=" * 55)
print(f"\nClass distribution in training set:")
for cls, count in zip(class_names, np.bincount(y_train)):
    pct = count / len(y_train) * 100
    bar = "█" * int(pct / 2)
    print(f"  {cls:<8} {count:>5}  ({pct:.1f}%)  {bar}")

# ============================================================
# 2. BEFORE vs AFTER — side by side comparison
# ============================================================

# --- Before (no balancing) ---
rf_before = RandomForestClassifier(n_estimators=100, max_depth=12,
                                    random_state=42, n_jobs=-1)
rf_before.fit(X_train, y_train)
pred_before = rf_before.predict(X_test)
acc_before  = accuracy_score(y_test, pred_before)

# --- After (balanced) ---  
rf_after = RandomForestClassifier(n_estimators=150, max_depth=15,
                                   class_weight="balanced", #the change done heree
                                   random_state=42, n_jobs=-1)
rf_after.fit(X_train, y_train)
pred_after = rf_after.predict(X_test)
acc_after  = accuracy_score(y_test, pred_after)

print(f"\n  Accuracy BEFORE balancing : {acc_before*100:.2f}%")
print(f"  Accuracy AFTER  balancing : {acc_after*100:.2f}%")

# ============================================================
# CHART — Side-by-side Confusion Matrices
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, pred, title in zip(
    axes,
    [pred_before, pred_after],
    ["Before (Imbalanced)", "After (Balanced ✅)"]
):
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)

plt.suptitle("Confusion Matrix: Before vs After Class Balancing",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("../visuals/12_confusion_before_after.png", bbox_inches="tight")
plt.show()
print("\nSaved → visuals/12_confusion_before_after.png")

# ============================================================
# CHART — Per-class F1 Score Comparison
# ============================================================
from sklearn.metrics import f1_score

f1_before = f1_score(y_test, pred_before, average=None)
f1_after  = f1_score(y_test, pred_after,  average=None)

x = np.arange(len(class_names))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width/2, f1_before * 100, width, label="Before", color="#90caf9", edgecolor="white")
bars2 = ax.bar(x + width/2, f1_after  * 100, width, label="After (Balanced)", color="#1565c0", edgecolor="white")

for bar in list(bars1) + list(bars2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([c.upper() for c in class_names])
ax.set_ylim(0, 115)
ax.set_title("F1-Score per Class: Before vs After Balancing",
             fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("F1-Score (%)")
ax.legend()
plt.tight_layout()
plt.savefig("../visuals/13_f1_comparison.png")
plt.show()
print("Saved → visuals/13_f1_comparison.png")

# ============================================================
# CHART — Feature Importance (improved model)
# ============================================================
importances = pd.Series(rf_after.feature_importances_, index=features).sort_values()
top3_thresh = importances.nlargest(3).min()

fig, ax = plt.subplots(figsize=(9, 6))
colors_feat = ["#1565c0" if v >= top3_thresh else "#90caf9" for v in importances.values]
ax.barh(importances.index, importances.values, color=colors_feat, edgecolor="white")
ax.set_title("Feature Importance — Improved Random Forest\n(darker = top 3)",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("../visuals/14_feature_importance_improved.png")
plt.show()
print("Saved → visuals/14_feature_importance_improved.png")

# ============================================================
# FULL CLASSIFICATION REPORT
# ============================================================
print("\n--- Classification Report (Improved Model) ---")
print(classification_report(y_test, pred_after, target_names=class_names))

# ============================================================
# CROSS VALIDATION (proves model is reliable, not just lucky)
# ============================================================
print("--- 5-Fold Cross Validation ---")
cv_scores = cross_val_score(rf_after, X, y, cv=5, scoring="accuracy", n_jobs=-1)
print(f"  Fold scores : {[f'{s*100:.2f}%' for s in cv_scores]}")
print(f"  Mean        : {cv_scores.mean()*100:.2f}%")
print(f"  Std Dev     : ±{cv_scores.std()*100:.2f}%")

# ============================================================
# PREDICT ON SAMPLE SCENARIOS
# ============================================================
print("\n--- Live Prediction: 3 Scenarios ---")

scenarios = [
    {"label": "Highway, 2 AM, fog, over-speeding",
     "data": {"hour":2,"is_weekend":1,"is_peak_hour":0,"lanes":2,
               "traffic_signal":0,"temperature":18,"risk_score":0.85,
               "road_type":"highway","weather":"fog","visibility":"low",
               "traffic_density":"high","cause":"over-speeding","state":"Maharashtra"}},
    {"label": "Urban road, 9 AM, clear, distraction",
     "data": {"hour":9,"is_weekend":0,"is_peak_hour":1,"lanes":4,
               "traffic_signal":1,"temperature":28,"risk_score":0.40,
               "road_type":"urban","weather":"clear","visibility":"high",
               "traffic_density":"medium","cause":"distraction","state":"Delhi"}},
    {"label": "Rural road, 5 PM, rain, drunk driving",
     "data": {"hour":17,"is_weekend":0,"is_peak_hour":1,"lanes":1,
               "traffic_signal":0,"temperature":24,"risk_score":0.70,
               "road_type":"rural","weather":"rain","visibility":"medium",
               "traffic_density":"low","cause":"drunk driving","state":"Punjab"}},
]

for sc in scenarios:
    s_df = pd.DataFrame([sc["data"]])
    for col in cat_cols:
        try:    s_df[col] = le_dict[col].transform(s_df[col].astype(str))
        except: s_df[col] = 0
    pred_enc  = rf_after.predict(s_df[features])[0]
    pred_prob = rf_after.predict_proba(s_df[features])[0]
    pred_lbl  = le_target.inverse_transform([pred_enc])[0]
    print(f"\n  📍 {sc['label']}")
    print(f"     Predicted : {pred_lbl.upper()}")
    for cls, prob in zip(class_names, pred_prob):
        bar = "█" * int(prob * 25)
        print(f"     {cls:<8} {prob*100:5.1f}%  {bar}")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 55)
print("FINAL PROJECT SUMMARY")
print("=" * 55)
print(f"  Dataset size        : 20,000 accidents")
print(f"  Features used       : {len(features)}")
print(f"  Best model          : Random Forest (Balanced)")
print(f"  Test accuracy       : {acc_after*100:.2f}%")
print(f"  Cross-val accuracy  : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
print(f"\n  Top 3 predictors:")
for feat, score in importances.nlargest(3).items():
    print(f"    {feat:<22} {score:.4f}")
print(f"\n  Charts saved (14 total) → visuals/")
print(f"  Maps  saved  (3 total)  → outputs/")
print("\n🎓 Project complete — ready for submission!")