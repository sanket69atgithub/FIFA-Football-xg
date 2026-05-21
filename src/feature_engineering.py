"""
feature_engineering.py — Transform raw shot events into ML-ready features.

Mathematical Logic:
    1. Distance: Euclidean distance from shot location to goal center.
       distance = sqrt((120 - x)^2 + (40 - y)^2)

    2. Angle: The angle subtended by the goal posts from the shot location.
       We compute vectors from shot point to each post, then use the
       atan2(|cross product|, dot product) formula for the angle between them.
       
       post_left  = (120, 36)
       post_right = (120, 44)
       vec_L = post_left - shot_point
       vec_R = post_right - shot_point
       angle = atan2(|vec_L x vec_R|, vec_L . vec_R)

       A wider angle => more goal visible => higher scoring probability.

    3. Freeze frame features: Count defenders in the shot cone and
       measure goalkeeper positioning.
"""

import numpy as np
import pandas as pd
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (GOAL_CENTER_X, GOAL_CENTER_Y, GOAL_POST_LEFT_Y,
                    GOAL_POST_RIGHT_Y, GOAL_WIDTH)


def compute_distance(x, y):
    """Euclidean distance from (x, y) to goal center (120, 40)."""
    return np.sqrt((GOAL_CENTER_X - x)**2 + (GOAL_CENTER_Y - y)**2)


def compute_angle(x, y):
    """
    Angle subtended by the goal posts from shot location (x, y).
    Uses the vector cross/dot product method for numerical stability.
    Returns angle in radians.
    """
    # Vectors from shot to each goal post
    vec_left = np.array([GOAL_CENTER_X - x, GOAL_POST_LEFT_Y - y])
    vec_right = np.array([GOAL_CENTER_X - x, GOAL_POST_RIGHT_Y - y])

    # Cross product magnitude (scalar in 2D)
    cross = np.abs(vec_left[0] * vec_right[1] - vec_left[1] * vec_right[0])
    # Dot product
    dot = vec_left[0] * vec_right[0] + vec_left[1] * vec_right[1]

    # Angle in radians; handle edge case where dot <= 0
    angle = np.arctan2(cross, dot)
    return angle


def compute_angle_vectorized(x_arr, y_arr):
    """Vectorized version of compute_angle for pandas Series."""
    vl_x = GOAL_CENTER_X - x_arr
    vl_y = GOAL_POST_LEFT_Y - y_arr
    vr_x = GOAL_CENTER_X - x_arr
    vr_y = GOAL_POST_RIGHT_Y - y_arr

    cross = np.abs(vl_x * vr_y - vl_y * vr_x)
    dot = vl_x * vr_x + vl_y * vr_y
    return np.arctan2(cross, dot)


def count_defenders_in_cone(freeze_frame, shot_x, shot_y):
    """
    Count opposition players within the triangle formed by the shot
    location and the two goal posts (the "shot cone").

    Uses the sign-of-cross-product method to test point-in-triangle.
    """
    if not isinstance(freeze_frame, list) or len(freeze_frame) == 0:
        return 0

    # Triangle vertices: shot point, left post, right post
    A = np.array([shot_x, shot_y])
    B = np.array([GOAL_CENTER_X, GOAL_POST_LEFT_Y])
    C = np.array([GOAL_CENTER_X, GOAL_POST_RIGHT_Y])

    count = 0
    for player in freeze_frame:
        if not player.get("teammate", True):  # opponent
            loc = player.get("location", [])
            if len(loc) >= 2:
                P = np.array([loc[0], loc[1]])
                # Barycentric / cross product test
                v0 = C - A
                v1 = B - A
                v2 = P - A
                d00 = np.dot(v0, v0)
                d01 = np.dot(v0, v1)
                d02 = np.dot(v0, v2)
                d11 = np.dot(v1, v1)
                d12 = np.dot(v1, v2)
                inv = d00 * d11 - d01 * d01
                if inv == 0:
                    continue
                u = (d11 * d02 - d01 * d12) / inv
                v = (d00 * d12 - d01 * d02) / inv
                if u >= 0 and v >= 0 and (u + v) <= 1:
                    count += 1
    return count


def get_gk_distance(freeze_frame):
    """
    Get the goalkeeper's distance from the goal center.
    If GK is off their line, there's more space to score.
    """
    if not isinstance(freeze_frame, list):
        return np.nan

    for player in freeze_frame:
        if player.get("position", {}).get("name", "") == "Goalkeeper":
            if not player.get("teammate", True):  # opponent GK
                loc = player.get("location", [])
                if len(loc) >= 2:
                    return np.sqrt(
                        (GOAL_CENTER_X - loc[0])**2 +
                        (GOAL_CENTER_Y - loc[1])**2
                    )
    return np.nan


def engineer_features(df):
    """
    Transform raw shot DataFrame into feature matrix + target vector.

    Features created:
        - distance: Euclidean distance to goal center
        - angle: Angle subtended by goal posts (radians)
        - angle_degrees: Same in degrees for interpretability
        - is_header: 1 if body part is Head
        - is_right_foot, is_left_foot: Foot indicators
        - is_volley, is_half_volley, is_lob: Technique indicators
        - is_open_play, is_from_corner, is_from_counter: Play pattern
        - is_free_kick, is_penalty: Set piece types
        - is_direct_free_kick: Shot type
        - under_pressure: Boolean
        - num_defenders_in_cone: Defenders blocking shot path
        - gk_distance: GK distance from goal center
        - is_central: Shot from central zone |y-40| < 8
        - distance_to_near_post: Min dist to either post
        - is_goal: Target variable (1=goal, 0=no goal)

    Returns (features_df, target_series, full_df_with_features)
    """
    df = df.copy()
    df = df.dropna(subset=["x", "y"])

    # ── Spatial features ──
    df["distance"] = compute_distance(df["x"].values, df["y"].values)
    df["angle"] = compute_angle_vectorized(df["x"].values, df["y"].values)
    df["angle_degrees"] = np.degrees(df["angle"])

    # Distance to nearest post
    dist_left = np.sqrt((GOAL_CENTER_X - df["x"])**2 + (GOAL_POST_LEFT_Y - df["y"])**2)
    dist_right = np.sqrt((GOAL_CENTER_X - df["x"])**2 + (GOAL_POST_RIGHT_Y - df["y"])**2)
    df["distance_to_near_post"] = np.minimum(dist_left, dist_right)

    df["is_central"] = (np.abs(df["y"] - GOAL_CENTER_Y) < GOAL_WIDTH).astype(int)

    # ── Body part ──
    bp = df.get("shot_body_part", pd.Series(dtype=str)).fillna("")
    df["is_header"] = bp.str.contains("Head", case=False, na=False).astype(int)
    df["is_right_foot"] = bp.str.contains("Right", case=False, na=False).astype(int)
    df["is_left_foot"] = bp.str.contains("Left", case=False, na=False).astype(int)

    # ── Preferred foot ──
    # Infer preferred foot by taking the mode of the player's shooting foot
    if "player" in df.columns:
        foot_shots = df[df["shot_body_part"].isin(["Right Foot", "Left Foot"])]
        if not foot_shots.empty:
            pref_foot = foot_shots.groupby("player")["shot_body_part"].agg(
                lambda x: x.value_counts().index[0] if not x.empty else "Right Foot"
            ).to_dict()
            df["is_preferred_foot"] = (
                df["shot_body_part"] == df["player"].map(pref_foot)
            ).astype(int)
        else:
            df["is_preferred_foot"] = df["is_right_foot"]  # fallback
    else:
        df["is_preferred_foot"] = df["is_right_foot"]  # fallback

    # ── Shot technique ──
    tech = df.get("shot_technique", pd.Series(dtype=str)).fillna("")
    df["is_volley"] = tech.str.contains("Volley", case=False, na=False).astype(int)
    df["is_half_volley"] = tech.str.contains("Half Volley", case=False, na=False).astype(int)
    df["is_lob"] = tech.str.contains("Lob", case=False, na=False).astype(int)

    # ── Play pattern / game situation ──
    pp = df.get("play_pattern", pd.Series(dtype=str)).fillna("")
    df["is_open_play"] = pp.str.contains("Regular Play", case=False, na=False).astype(int)
    df["is_from_corner"] = pp.str.contains("Corner", case=False, na=False).astype(int)
    df["is_from_counter"] = pp.str.contains("Counter", case=False, na=False).astype(int)

    # ── Shot type (free kick, penalty) ──
    st = df.get("shot_type", pd.Series(dtype=str)).fillna("")
    df["is_free_kick"] = st.str.contains("Free Kick", case=False, na=False).astype(int)
    df["is_penalty"] = st.str.contains("Penalty", case=False, na=False).astype(int)

    # ── Pressure ──
    df["under_pressure"] = df.get("under_pressure", pd.Series(dtype=float)).fillna(0).astype(int)

    # ── Freeze frame features (these are slower — applied row-wise) ──
    has_ff = "shot_freeze_frame" in df.columns
    if has_ff:
        df["num_defenders_in_cone"] = df.apply(
            lambda r: count_defenders_in_cone(r.get("shot_freeze_frame"), r["x"], r["y"]),
            axis=1
        )
        df["gk_distance"] = df["shot_freeze_frame"].apply(get_gk_distance)
    else:
        df["num_defenders_in_cone"] = 0
        df["gk_distance"] = np.nan

    df["gk_distance"] = df["gk_distance"].fillna(df["gk_distance"].median() if df["gk_distance"].notna().any() else 0)

    # ── Target variable ──
    outcome = df.get("shot_outcome", pd.Series(dtype=str)).fillna("")
    df["is_goal"] = outcome.str.contains("Goal", case=False, na=False).astype(int)

    # ── Select feature columns ──
    feature_cols = [
        "distance", "angle", "distance_to_near_post", "is_central",
        "is_header", "is_right_foot", "is_left_foot", "is_preferred_foot",
        "is_volley", "is_half_volley", "is_lob",
        "is_open_play", "is_from_corner", "is_from_counter",
        "is_free_kick", "is_penalty",
        "under_pressure", "num_defenders_in_cone", "gk_distance",
    ]

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    X = df[feature_cols].copy()
    y = df["is_goal"].copy()

    return X, y, df


def engineer_psxg_features(df):
    """
    Engineer features for the Post-Shot xG (PSxG) model.
    Filters the DataFrame to ONLY include shots on target (Goals + Saves).
    Returns X (features), y (target), and the filtered dataframe.
    """
    target_outcomes = ["Goal", "Saved"]
    if "shot_outcome" not in df.columns:
        return None, None, None

    df_psxg = df[df["shot_outcome"].isin(target_outcomes)].copy()

    # If base features aren't calculated, we need to calculate them,
    # but normally this is called after engineer_features.
    if "end_y" not in df_psxg.columns or "end_z" not in df_psxg.columns:
        return None, None, None

    # Calculate distance from center of goal on the Y-axis
    df_psxg["end_y_distance"] = np.abs(df_psxg["end_y"] - GOAL_CENTER_Y)
    df_psxg["end_z"] = df_psxg["end_z"].fillna(0.0)

    # Handle missing base features (just in case)
    if "distance" not in df_psxg.columns:
        df_psxg["distance"] = compute_distance(df_psxg["x"], df_psxg["y"])
    if "angle" not in df_psxg.columns:
        df_psxg["angle"] = compute_angle_vectorized(df_psxg["x"], df_psxg["y"])

    feature_cols = [
        "distance", "angle", "is_header", "is_preferred_foot",
        "end_y_distance", "end_z"
    ]
    
    for col in feature_cols:
        if col not in df_psxg.columns:
            df_psxg[col] = 0

    X = df_psxg[feature_cols]
    y = (df_psxg["shot_outcome"] == "Goal").astype(int)
    
    return X, y, df_psxg
