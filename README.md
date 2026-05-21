# ⚽ FIFA World Cup 2026 — Advanced xG Analytics Dashboard

![Dashboard Preview](https://img.shields.io/badge/Status-Active-brightgreen) ![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue) ![Framework](https://img.shields.io/badge/Streamlit-UI-red) ![ML Model](https://img.shields.io/badge/Model-XGBoost-orange)

An end-to-end **Expected Goals (xG)** machine learning pipeline and interactive dashboard. Built using **StatsBomb open data**, this project analyzes over 10,000 shots across 9 major international and club competitions to predict the probability of a goal being scored.

This repository demonstrates a full-stack data science workflow: from data engineering and feature extraction to training a calibrated XGBoost model and deploying an interactive Streamlit UI.

---

## 🏗️ Architecture & Tech Stack

- **Data Engineering**: `pandas`, `statsbombpy` (Multi-threaded API extraction)
- **Machine Learning**: `xgboost`, `scikit-learn` (CalibratedClassifierCV)
- **Visualization**: `streamlit`, `plotly`, `mplsoccer`, `matplotlib`
- **Spatial Analysis**: `scipy` (Gaussian KDE for player hotspots)

```text
fifa/
├── app.py                    # Streamlit dashboard (8 tabs, 5 advanced features)
├── config.py                 # Pitch dimensions, competition IDs, styling tokens
├── requirements.txt
├── README.md                 # Project documentation
├── scripts/
│   ├── fetch_data.py         # Sequential data pipeline to build Parquet cache
│   └── train_model.py        # End-to-end ML training pipeline
├── src/
│   ├── data_acquisition.py   # Modular StatsBomb API fetchers
│   ├── feature_engineering.py# Geometry, spatial, and contextual feature extraction
│   ├── model.py              # XGBoost training with Platt scaling
│   ├── spatial_analysis.py   # xG heatmap grids
│   └── visualizations.py     # Plotly and mplsoccer pitch generators
└── data/                     # Data cache (Parquet) and trained models (Joblib)
```

---

## 🚀 Quick Start (Local Deployment)

Want to run this dashboard on your own machine? It takes just 3 commands.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the ML Model:**
   This script will download ~10,000 shots, engineer 18 features (angles, distances, defender cones), and train the XGBoost model. *The first run takes ~5 minutes to download data.*
   ```bash
   python scripts/train_model.py
   ```

3. **Launch the Dashboard:**
   ```bash
   streamlit run app.py
   ```
   Navigate to `http://localhost:8501` to view the app!

---

## 🧠 The Machine Learning Model (xG)

Expected Goals (xG) is a statistical metric used in football to evaluate the quality of a scoring opportunity.

- **Algorithm**: XGBoost binary classifier (300 trees, max depth 5)
- **Class Imbalance Handling**: `scale_pos_weight = 7.4` (approx. 10% goal conversion rate)
- **Probability Calibration**: Platt scaling via `CalibratedClassifierCV` to ensure predictions represent true probabilities.
- **Performance**: 
  - **Log Loss**: `0.2870`
  - **ROC-AUC**: `0.8020`

### Feature Engineering (18 Features)
I engineered features based on advanced football geometry and physics:
1. **Spatial**: Distance to goal, shot angle (radians), distance to near post, is_central.
2. **Defender Cone (Barycentric Coordinates)**: Uses Statsbomb 360/Freeze-Frame data to calculate exactly how many defenders are inside the triangle formed by the ball and the two goalposts. This is the **#1 most important feature** in the model.
3. **Contextual**: Header, volley, weak foot, open play, counter-attack, under pressure.

---

## 📊 Dashboard Features

The Streamlit UI provides 8 distinct tabs for deep tactical analysis:

| Module | Features |
|---|---|
| **📋 Team Overview** | KPI metric cards, spatial shot maps, top scorers tables, and **xA (Expected Assists) playmakers** charts. |
| **🎯 Player Deep Dive** | Gaussian KDE shot hotspots, xG timeline, and **head-to-head radar charts** for player comparison. |
| **🧤 Goalkeeper Analysis** | Uses **Post-Shot xG (PSxG)** to calculate exactly how many *Goals Prevented* a goalkeeper contributed. |
| **⏱️ Match Flow** | Cumulative xG flow charts visualizing momentum shifts, annotated with actual goals. |
| **🎮 What-If Simulator** | Click anywhere on a virtual pitch, toggle conditions (e.g. "Header", "Counter Attack"), and see the model's live probability prediction. |
| **🔥 spatial xG** | A dense Plotly heatmap showing the most dangerous scoring zones on the pitch. |
| **📈 Model Metrics** | Transparent ML evaluation: ROC curves, calibration plots, and feature importance bar charts. |
| **🃏 Fun & Games** | Interactive modules like "Player Trading Cards" (dynamic FIFA-style ratings based on real stats) and "Beat the Model" (a guessing game). |

---

## 🏆 Data Acknowledgment
All event-level and freeze-frame data is generously provided by the **[StatsBomb Open Data](https://github.com/statsbomb/open-data)** initiative. 
*(Dataset encompasses 396 matches across the World Cup, Euros, Copa America, and top European domestic leagues).*
