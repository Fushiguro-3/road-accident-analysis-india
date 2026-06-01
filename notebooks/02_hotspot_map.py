# ============================================================
#  ROAD ACCIDENT ANALYSIS - Step 2: Interactive Hotspot Map
#  Place this file in: road_accident_project/notebooks/
#  Run with: python 02_hotspot_map.py
# ============================================================

import pandas as pd
import folium
from folium.plugins import HeatMap, MarkerCluster
import os

os.makedirs("../outputs", exist_ok=True)

# ── Load data ────────────────────────────────────────────────
df = pd.read_csv("../data/indian_roads_dataset.csv")
df = df.dropna(subset=["latitude", "longitude"])

print(f"Loaded {len(df):,} records with valid coordinates.")

# ── Severity colours ─────────────────────────────────────────
severity_color = {"fatal": "red", "major": "orange", "minor": "green"}

# ============================================================
# MAP 1 — HEATMAP (all accidents)
# ============================================================
print("\nBuilding heatmap...")

m_heat = folium.Map(
    location=[20.5937, 78.9629],   # centre of India
    zoom_start=5,
    tiles="CartoDB dark_matter"
)

# Add heatmap layer
heat_data = df[["latitude", "longitude"]].values.tolist()
HeatMap(
    heat_data,
    radius=8,
    blur=12,
    max_zoom=10,
    gradient={"0.2": "blue", "0.5": "yellow", "0.8": "orange", "1.0": "red"}
).add_to(m_heat)

folium.LayerControl().add_to(m_heat)

# Title
title_html = """
<div style="position:fixed; top:15px; left:50%; transform:translateX(-50%);
     background:#1a1a2e; color:white; padding:10px 24px; border-radius:8px;
     font-size:16px; font-family:Arial; font-weight:bold; z-index:9999;
     box-shadow:0 2px 8px rgba(0,0,0,0.5);">
  🗺️ India Road Accident Heatmap
</div>
"""
m_heat.get_root().html.add_child(folium.Element(title_html))

heat_path = "../outputs/map_01_heatmap.html"
m_heat.save(heat_path)
print(f"Saved → {heat_path}")

# ============================================================
# MAP 2 — FATAL ACCIDENTS CLUSTERED MARKERS
# ============================================================
print("\nBuilding fatal accident cluster map...")

m_fatal = folium.Map(
    location=[20.5937, 78.9629],
    zoom_start=5,
    tiles="CartoDB positron"
)

fatal_df = df[df["accident_severity"] == "fatal"].copy()
cluster = MarkerCluster(name="Fatal Accidents").add_to(m_fatal)

for _, row in fatal_df.iterrows():
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=5,
        color="red",
        fill=True,
        fill_color="red",
        fill_opacity=0.7,
        popup=folium.Popup(
            f"""
            <b>State:</b> {row['state']}<br>
            <b>City:</b> {row['city']}<br>
            <b>Cause:</b> {row['cause']}<br>
            <b>Weather:</b> {row['weather']}<br>
            <b>Road:</b> {row['road_type']}<br>
            <b>Date:</b> {row['date']}<br>
            <b>Hour:</b> {row['hour']}:00
            """,
            max_width=200
        )
    ).add_to(cluster)

folium.LayerControl().add_to(m_fatal)

title_html2 = """
<div style="position:fixed; top:15px; left:50%; transform:translateX(-50%);
     background:#c0392b; color:white; padding:10px 24px; border-radius:8px;
     font-size:16px; font-family:Arial; font-weight:bold; z-index:9999;
     box-shadow:0 2px 8px rgba(0,0,0,0.5);">
  🔴 Fatal Accident Hotspots — India
</div>
"""
m_fatal.get_root().html.add_child(folium.Element(title_html2))

fatal_path = "../outputs/map_02_fatal_hotspots.html"
m_fatal.save(fatal_path)
print(f"Saved → {fatal_path}")

# ============================================================
# MAP 3 — SEVERITY-COLOUR CODED MAP (sample of 1500 points)
# ============================================================
print("\nBuilding severity colour-coded map...")

m_sev = folium.Map(
    location=[20.5937, 78.9629],
    zoom_start=5,
    tiles="OpenStreetMap"
)

# Sample to keep map fast
sample_df = df.sample(n=min(1500, len(df)), random_state=42)

for _, row in sample_df.iterrows():
    color = severity_color.get(row["accident_severity"], "blue")
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=4,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.65,
        popup=folium.Popup(
            f"""
            <b>Severity:</b> {row['accident_severity'].upper()}<br>
            <b>State:</b> {row['state']}<br>
            <b>Cause:</b> {row['cause']}<br>
            <b>Weather:</b> {row['weather']}<br>
            <b>Road:</b> {row['road_type']}
            """,
            max_width=180
        )
    ).add_to(m_sev)

# Legend
legend_html = """
<div style="position:fixed; bottom:40px; left:30px; background:white;
     padding:12px 18px; border-radius:8px; font-family:Arial; font-size:13px;
     box-shadow:0 2px 8px rgba(0,0,0,0.3); z-index:9999;">
  <b>Accident Severity</b><br><br>
  <span style="color:red; font-size:18px;">●</span> Fatal<br>
  <span style="color:orange; font-size:18px;">●</span> Major<br>
  <span style="color:green; font-size:18px;">●</span> Minor
</div>
"""
m_sev.get_root().html.add_child(folium.Element(legend_html))

title_html3 = """
<div style="position:fixed; top:15px; left:50%; transform:translateX(-50%);
     background:#1a3a5c; color:white; padding:10px 24px; border-radius:8px;
     font-size:16px; font-family:Arial; font-weight:bold; z-index:9999;
     box-shadow:0 2px 8px rgba(0,0,0,0.5);">
  📍 Accident Severity Map — India
</div>
"""
m_sev.get_root().html.add_child(folium.Element(title_html3))

sev_path = "../outputs/map_03_severity_map.html"
m_sev.save(sev_path)
print(f"Saved → {sev_path}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 55)
print("MAP SUMMARY")
print("=" * 55)
print(f"  Total points plotted (heatmap)    : {len(df):,}")
print(f"  Fatal accidents mapped            : {len(fatal_df):,}")
print(f"  Severity map sample               : {len(sample_df):,}")
print("""
3 interactive HTML maps saved to outputs/:
  map_01_heatmap.html        ← open in browser
  map_02_fatal_hotspots.html ← click any marker for details
  map_03_severity_map.html   ← colour coded by severity
""")
print("Next step → run 03_ML_model.py")