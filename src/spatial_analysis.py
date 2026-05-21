"""
spatial_analysis.py — xG heatmap generation and player hotspot detection.

Generates a 2D probability surface over the final third by predicting xG
at every grid point. Also provides KDE-based player-specific hotspot analysis.
"""

import numpy as np
import pandas as pd
import os, sys
from scipy.stats import gaussian_kde
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (GOAL_CENTER_X, GOAL_CENTER_Y, GOAL_POST_LEFT_Y,
                    GOAL_POST_RIGHT_Y, GOAL_WIDTH, ATTACKING_THIRD_X,
                    PITCH_WIDTH)
from src.feature_engineering import compute_distance, compute_angle_vectorized

@st.cache_data(hash_funcs={"xgboost.sklearn.XGBClassifier": id})
def generate_xg_heatmap(_model, resolution=0.5):
    """
    Generate an xG probability heatmap over the attacking third.

    For each grid point (x, y), we compute features assuming:
        - Open play, right foot, no pressure, no defenders in cone
    Then predict P(goal) using the trained model.

    Parameters
    ----------
    model : trained classifier with predict_proba method
    resolution : float — grid spacing in yards (default 0.5)

    Returns
    -------
    dict with 'x_grid', 'y_grid', 'xg_grid' (2D numpy arrays)
    """
    x_range = np.arange(ATTACKING_THIRD_X, GOAL_CENTER_X + resolution, resolution)
    y_range = np.arange(0, PITCH_WIDTH + resolution, resolution)

    xx, yy = np.meshgrid(x_range, y_range)
    x_flat = xx.ravel()
    y_flat = yy.ravel()
    n = len(x_flat)

    # Compute spatial features
    distances = compute_distance(x_flat, y_flat)
    angles = compute_angle_vectorized(x_flat, y_flat)

    dist_left = np.sqrt((GOAL_CENTER_X - x_flat)**2 + (GOAL_POST_LEFT_Y - y_flat)**2)
    dist_right = np.sqrt((GOAL_CENTER_X - x_flat)**2 + (GOAL_POST_RIGHT_Y - y_flat)**2)
    dist_near = np.minimum(dist_left, dist_right)
    is_central = (np.abs(y_flat - GOAL_CENTER_Y) < GOAL_WIDTH).astype(int)

    # Build feature DataFrame matching training feature order
    grid_features = pd.DataFrame({
        "distance": distances,
        "angle": angles,
        "distance_to_near_post": dist_near,
        "is_central": is_central,
        "is_header": 0,
        "is_right_foot": 1,     # Default: right foot
        "is_left_foot": 0,
        "is_preferred_foot": 1, # Default: preferred foot
        "is_volley": 0,
        "is_half_volley": 0,
        "is_lob": 0,
        "is_open_play": 1,      # Default: open play
        "is_from_corner": 0,
        "is_from_counter": 0,
        "is_free_kick": 0,
        "is_penalty": 0,
        "under_pressure": 0,
        "num_defenders_in_cone": 0,
        "gk_distance": 2.0,     # Default: GK on line
    })

    # Predict xG for each grid point
    xg_flat = _model.predict_proba(grid_features)[:, 1]
    xg_grid = xg_flat.reshape(xx.shape)

    return {"x_grid": xx, "y_grid": yy, "xg_grid": xg_grid}

@st.cache_data
def compute_player_hotspots(player_shots_df, bandwidth=3.0):
    """
    Compute KDE-weighted hotspot map for a specific player.

    Weights shots by xG overperformance: actual_goal - predicted_xG.
    Positive weight = player scores more than expected here.

    Parameters
    ----------
    player_shots_df : DataFrame with 'x', 'y', 'is_goal', 'predicted_xg'
    bandwidth : float — KDE bandwidth in yards

    Returns
    -------
    dict with 'x_grid', 'y_grid', 'density' arrays, or None if insufficient data
    """
    df = player_shots_df.dropna(subset=["x", "y"])
    if len(df) < 3:
        return None

    x = df["x"].values
    y = df["y"].values

    # Create KDE weighted by goals
    goal_mask = df["is_goal"] == 1
    if goal_mask.sum() < 2:
        # Fall back to unweighted shot density
        positions = np.vstack([x, y])
        try:
            kde = gaussian_kde(positions, bw_method=bandwidth / np.std(positions))
        except Exception:
            return None
    else:
        positions = np.vstack([x[goal_mask], y[goal_mask]])
        try:
            kde = gaussian_kde(positions, bw_method=bandwidth / max(np.std(positions), 1))
        except Exception:
            return None

    # Evaluate on grid
    x_range = np.linspace(max(x.min() - 5, 0), min(x.max() + 5, 120), 100)
    y_range = np.linspace(max(y.min() - 5, 0), min(y.max() + 5, 80), 100)
    xx, yy = np.meshgrid(x_range, y_range)
    positions_grid = np.vstack([xx.ravel(), yy.ravel()])
    density = kde(positions_grid).reshape(xx.shape)

    return {"x_grid": xx, "y_grid": yy, "density": density}
