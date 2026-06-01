# ============================================================
#  ROAD ACCIDENT ANALYSIS - Step 1: EDA & Visualizations
#  Place this file in: road_accident_project/notebooks/
#  Run with: python 01_EDA.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

# ── Output folder ────────────────────────────────────────────
os.makedirs("../visuals", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 150, "figure.figsize": (10, 5)})

# ============================================================
# 1. LOAD & PREVIEW DATA
# ============================================================
df = pd.read_csv("../data/indian_roads_dataset.csv")

print("=" * 55)
print("DATASET OVERVIEW")
print("=" * 55)
print(f"  Rows    : {df.shape[0]:,}")
print(f"  Columns : {df.shape[1]}")
print(f"\nColumn names:\n  {list(df.columns)}\n")
print("First 3 rows:")
print(df.head(3).to_string())

# ============================================================
# 2. BASIC CLEANING
# ============================================================
print("\n\nMissing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Convert date column
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["month"] = df["date"].dt.month
df["year"]  = df["date"].dt.year
df["month_name"] = df["date"].dt.strftime("%b")

print("\nSeverity distribution:")
print(df["accident_severity"].value_counts())
print("\nTop 10 states:")
print(df["state"].value_counts().head(10))

# ============================================================
# CHART 1 — Accidents by Severity
# ============================================================
fig, ax = plt.subplots()
colors = {"fatal": "#d32f2f", "major": "#f57c00", "minor": "#388e3c"}
counts = df["accident_severity"].value_counts()
bars = ax.bar(counts.index, counts.values,
              color=[colors.get(s, "#1976d2") for s in counts.index],
              edgecolor="white", linewidth=0.8, width=0.5)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f"{bar.get_height():,}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("Accidents by Severity", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Severity Level"); ax.set_ylabel("Number of Accidents")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig("../visuals/01_severity_distribution.png")
plt.show()
print("Saved → visuals/01_severity_distribution.png")

# ============================================================
# CHART 2 — Top 10 States by Accidents
# ============================================================
fig, ax = plt.subplots(figsize=(11, 5))
top_states = df["state"].value_counts().head(10)
palette = sns.color_palette("Blues_r", len(top_states))
bars = ax.barh(top_states.index[::-1], top_states.values[::-1],
               color=palette[::-1], edgecolor="white")
for bar in bars:
    ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():,}", va="center", fontsize=10)
ax.set_title("Top 10 States by Number of Accidents", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Number of Accidents")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig("../visuals/02_top_states.png")
plt.show()
print("Saved → visuals/02_top_states.png")

# ============================================================
# CHART 3 — Accidents by Hour of Day
# ============================================================
fig, ax = plt.subplots()
hourly = df.groupby("hour").size().reset_index(name="count")
ax.plot(hourly["hour"], hourly["count"], color="#1565c0", linewidth=2.5, marker="o", markersize=5)
ax.fill_between(hourly["hour"], hourly["count"], alpha=0.15, color="#1565c0")
ax.set_title("Accident Frequency by Hour of Day", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Hour (0 = Midnight, 12 = Noon)"); ax.set_ylabel("Number of Accidents")
ax.set_xticks(range(0, 24))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig("../visuals/03_accidents_by_hour.png")
plt.show()
print("Saved → visuals/03_accidents_by_hour.png")

# ============================================================
# CHART 4 — Accidents by Day of Week
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5))
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
day_counts = df["day_of_week"].value_counts().reindex(day_order)
bar_colors = ["#d32f2f" if d in ["Saturday", "Sunday"] else "#1976d2" for d in day_order]
bars = ax.bar(day_counts.index, day_counts.values, color=bar_colors, edgecolor="white", width=0.6)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f"{int(bar.get_height()):,}", ha="center", fontsize=9, fontweight="bold")
ax.set_title("Accidents by Day of Week  (red = weekend)", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Number of Accidents")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig("../visuals/04_accidents_by_day.png")
plt.show()
print("Saved → visuals/04_accidents_by_day.png")

# ============================================================
# CHART 5 — Top Causes of Accidents
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
cause_counts = df["cause"].value_counts()
palette = sns.color_palette("OrRd_r", len(cause_counts))
bars = ax.barh(cause_counts.index[::-1], cause_counts.values[::-1],
               color=palette[::-1], edgecolor="white")
for bar in bars:
    ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():,}", va="center", fontsize=10)
ax.set_title("Accidents by Cause", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Number of Accidents")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig("../visuals/05_cause_of_accidents.png")
plt.show()
print("Saved → visuals/05_cause_of_accidents.png")

# ============================================================
# CHART 6 — Weather vs Severity Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
weather_sev = pd.crosstab(df["weather"], df["accident_severity"])
sns.heatmap(weather_sev, annot=True, fmt="d", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={"label": "Count"})
ax.set_title("Weather Condition vs Accident Severity", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Severity"); ax.set_ylabel("Weather")
plt.tight_layout()
plt.savefig("../visuals/06_weather_vs_severity.png")
plt.show()
print("Saved → visuals/06_weather_vs_severity.png")

# ============================================================
# CHART 7 — Road Type vs Severity
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
road_sev = pd.crosstab(df["road_type"], df["accident_severity"], normalize="index") * 100
road_sev.plot(kind="bar", ax=ax, color=["#d32f2f", "#f57c00", "#388e3c"],
              edgecolor="white", width=0.6)
ax.set_title("Road Type vs Severity (% share)", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Road Type"); ax.set_ylabel("Percentage (%)")
ax.legend(title="Severity")
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
plt.tight_layout()
plt.savefig("../visuals/07_road_type_vs_severity.png")
plt.show()
print("Saved → visuals/07_road_type_vs_severity.png")

# ============================================================
# CHART 8 — Monthly Trend
# ============================================================
fig, ax = plt.subplots()
month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
monthly = df.groupby("month_name").size().reindex(month_order)
ax.plot(monthly.index, monthly.values, color="#6a1b9a", linewidth=2.5, marker="s", markersize=6)
ax.fill_between(range(len(monthly)), monthly.values, alpha=0.1, color="#6a1b9a")
ax.set_xticks(range(len(monthly))); ax.set_xticklabels(monthly.index)
ax.set_title("Monthly Accident Trend", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Month"); ax.set_ylabel("Number of Accidents")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig("../visuals/08_monthly_trend.png")
plt.show()
print("Saved → visuals/08_monthly_trend.png")

# ============================================================
# SUMMARY STATS
# ============================================================
print("\n" + "=" * 55)
print("KEY FINDINGS SUMMARY")
print("=" * 55)
print(f"  Total accidents analysed : {len(df):,}")
print(f"  Fatal accidents          : {(df['accident_severity']=='fatal').sum():,}  ({(df['accident_severity']=='fatal').mean()*100:.1f}%)")
print(f"  Most accident-prone state: {df['state'].value_counts().idxmax()}")
print(f"  Most dangerous hour      : {df['hour'].value_counts().idxmax()}:00")
print(f"  Most common cause        : {df['cause'].value_counts().idxmax()}")
print(f"  Most dangerous road type : {df.groupby('road_type')['accident_severity'].apply(lambda x: (x=='fatal').mean()).idxmax()}")
print(f"  Peak accident month      : {df['month_name'].value_counts().idxmax()}")
print("=" * 55)
print("\nAll 8 charts saved to the visuals/ folder!")
print("Next step → run 02_hotspot_map.py")