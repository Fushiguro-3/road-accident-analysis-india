# Road Accident Analysis & Hotspot Prediction in India

An end-to-end Data Science project analyzing 20,000 Indian road
accident records using EDA, geospatial mapping, and machine learning.

## Project Structure
road_accident_project/
├── data/               ← dataset (not pushed, see below)
├── notebooks/
│   ├── 01_EDA.py
│   ├── 02_hotspot_map.py
│   ├── 03_ML_model.py
│   └── 03b_ML_improved.py
├── visuals/            ← 14 generated charts
├── outputs/            ← 3 interactive HTML maps
└── README.md

## Key Findings
- Fatal accident rate: **14.9%** (3× global average)
- Most dangerous hour: **2 AM**
- Top cause: **Driver distraction**
- Most accident-prone state: **Maharashtra**

## ML Model
- Algorithm: Random Forest Classifier
- Cross-validated accuracy: **66.17% ± 0.50%**
- Fixed class imbalance using `class_weight='balanced'`

## Technologies Used
Python · Pandas · NumPy · Matplotlib · Seaborn · Folium · Scikit-learn

## Dataset
Download the dataset from
[Kaggle](https://www.kaggle.com/datasets/s3programmer/road-accident-data-india)
and place it in the `data/` folder.



