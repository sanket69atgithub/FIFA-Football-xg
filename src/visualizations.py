"""
visualizations.py — Pitch plots, shot maps, heatmaps, and model evaluation charts.

Uses mplsoccer for pitch rendering and matplotlib for statistical plots.
All functions return matplotlib Figure objects for embedding in Streamlit.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import plotly.graph_objects as go
import plotly.express as px
from mplsoccer import Pitch, VerticalPitch
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import COLORS


def draw_plotly_pitch(fig, half=True):
    """Adds a realistic StatsBomb football pitch (120x80) to a Plotly figure."""
    line_color = "#FFFFFF"
    grass_dark = "#2E7D32"
    grass_light = "#388E3C"

    shapes = []
    
    # Base grass layer
    shapes.append(dict(type="rect", x0=-5, y0=-5, x1=125, y1=85, fillcolor=grass_dark, line_width=0, layer="below"))
    
    # Alternating grass stripes (approx 10 yard stripes)
    stripe_width = 120 / 12
    for i in range(12):
        if i % 2 == 0:
            shapes.append(dict(type="rect", x0=i*stripe_width, y0=-5, x1=(i+1)*stripe_width, y1=85, 
                               fillcolor=grass_light, line_width=0, layer="below"))

    # Outer bounds
    shapes.append(dict(type="rect", x0=0, y0=0, x1=120, y1=80, line=dict(color=line_color, width=2), fillcolor="rgba(0,0,0,0)", layer="below"))
    
    if not half:
        # Center line and circle
        shapes.append(dict(type="line", x0=60, y0=0, x1=60, y1=80, line=dict(color=line_color, width=2), layer="below"))
        shapes.append(dict(type="circle", x0=50, y0=30, x1=70, y1=50, line=dict(color=line_color, width=2), layer="below"))
        shapes.append(dict(type="circle", x0=59.5, y0=39.5, x1=60.5, y1=40.5, fillcolor=line_color, line_color=line_color, layer="below"))

    # Penalty Areas
    shapes.append(dict(type="rect", x0=0, y0=18, x1=18, y1=62, line=dict(color=line_color, width=2), fillcolor="rgba(0,0,0,0)", layer="below"))
    shapes.append(dict(type="rect", x0=102, y0=18, x1=120, y1=62, line=dict(color=line_color, width=2), fillcolor="rgba(0,0,0,0)", layer="below"))

    # 6-yard boxes
    shapes.append(dict(type="rect", x0=0, y0=30, x1=6, y1=50, line=dict(color=line_color, width=2), fillcolor="rgba(0,0,0,0)", layer="below"))
    shapes.append(dict(type="rect", x0=114, y0=30, x1=120, y1=50, line=dict(color=line_color, width=2), fillcolor="rgba(0,0,0,0)", layer="below"))

    # Goals
    shapes.append(dict(type="rect", x0=-2, y0=36, x1=0, y1=44, line=dict(color=line_color, width=2), fillcolor="rgba(0,0,0,0)", layer="below"))
    shapes.append(dict(type="rect", x0=120, y0=36, x1=122, y1=44, line=dict(color=line_color, width=2), fillcolor="rgba(0,0,0,0)", layer="below"))

    # Penalty spots
    shapes.append(dict(type="circle", x0=11.5, y0=39.5, x1=12.5, y1=40.5, fillcolor=line_color, line_color=line_color, layer="below"))
    shapes.append(dict(type="circle", x0=107.5, y0=39.5, x1=108.5, y1=40.5, fillcolor=line_color, line_color=line_color, layer="below"))

    fig.update_layout(
        shapes=shapes,
        xaxis=dict(range=[60 if half else -5, 125], visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-5, 85], visible=False),
        plot_bgcolor=grass_dark,
        paper_bgcolor=grass_dark,
        margin=dict(l=0, r=0, t=50, b=0),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="white"))
    )
    return fig


def plot_shot_map_plotly(shots_df, title="Interactive Shot Map"):
    """
    Plot shots on an interactive Plotly pitch.
    Hover shows player, minute, xG, and outcome.
    """
    df = shots_df.dropna(subset=["x", "y"]).copy()
    
    xg_col = None
    for col in ["predicted_xg", "shot_statsbomb_xg"]:
        if col in df.columns:
            xg_col = col
            break
    if xg_col is None:
        df["_xg"] = 0.1
        xg_col = "_xg"

    # Determine goal mask safely
    if "is_goal" in df.columns:
        goal_mask = df["is_goal"].fillna(0).astype(int) == 1
    elif "shot_outcome" in df.columns:
        goal_mask = df["shot_outcome"].fillna("").str.contains("Goal", case=False, na=False)
    else:
        goal_mask = pd.Series(False, index=df.index)

    df["Outcome"] = np.where(goal_mask, "Goal", "No Goal")
    df["Color"] = np.where(goal_mask, COLORS["goal"], COLORS["no_goal"])
    df["Symbol"] = np.where(goal_mask, "star", "circle")
    
    # Hover text
    player_col = df["player"] if "player" in df.columns else "Unknown"
    minute_col = df["minute"] if "minute" in df.columns else "Unknown"
    df["hover_text"] = df.apply(
        lambda r: f"<b>{r.get('player', 'Unknown')}</b><br>"
                  f"Minute: {r.get('minute', 'Unknown')}'<br>"
                  f"xG: {r.get(xg_col, 0):.3f}<br>"
                  f"Outcome: {r.get('shot_outcome', r['Outcome'])}", 
        axis=1
    )

    fig = go.Figure()

    # Plot Non-goals
    ng = df[df["Outcome"] == "No Goal"]
    if not ng.empty:
        fig.add_trace(go.Scatter(
            x=ng["x"], y=ng["y"],
            mode="markers",
            marker=dict(
                size=ng[xg_col].fillna(0.05) * 40 + 8,
                color=COLORS["no_goal"],
                line=dict(width=1, color="white"),
                symbol="circle",
                opacity=0.6
            ),
            text=ng["hover_text"],
            hoverinfo="text",
            name="No Goal"
        ))

    # Plot Goals
    g = df[df["Outcome"] == "Goal"]
    if not g.empty:
        fig.add_trace(go.Scatter(
            x=g["x"], y=g["y"],
            mode="markers",
            marker=dict(
                size=g[xg_col].fillna(0.05) * 40 + 12,
                color=COLORS["goal"],
                line=dict(width=1.5, color="white"),
                symbol="star",
                opacity=0.9
            ),
            text=g["hover_text"],
            hoverinfo="text",
            name="Goal"
        ))

    fig = draw_plotly_pitch(fig, half=True)
    fig.update_layout(title=dict(text=title, font=dict(size=20, color="white", family="Inter")))
    
    return fig

# Keeping legacy plot_shot_map for backward compatibility if needed, but renaming is cleaner.


def plot_xg_heatmap(heatmap_data, title="xG Probability Heatmap", figsize=(12, 8)):
    """
    Plot a 2D xG probability surface on the attacking half.
    """
    fig, ax = plt.subplots(figsize=figsize)
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#2E7D32",
                  line_color="#FFFFFF", stripe=True, stripe_color="#388E3C", half=True)
    pitch.draw(ax=ax)

    cmap = plt.cm.get_cmap("YlOrRd")
    im = ax.pcolormesh(
        heatmap_data["x_grid"], heatmap_data["y_grid"], heatmap_data["xg_grid"],
        cmap=cmap, alpha=0.7, shading="auto", zorder=2
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("xG Probability", color=COLORS["text"], fontsize=12)
    cbar.ax.yaxis.set_tick_params(color=COLORS["text"])
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=COLORS["text"])

    ax.set_title(title, color=COLORS["text"], fontsize=16, fontweight="bold", pad=15)
    fig.patch.set_facecolor(COLORS["dark_bg"])
    plt.tight_layout()
    return fig


def plot_player_hotspots(hotspot_data, player_shots, player_name="Player",
                         figsize=(12, 8)):
    """Plot KDE hotspot contours with actual shot locations overlaid."""
    fig, ax = plt.subplots(figsize=figsize)
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#2E7D32",
                  line_color="#FFFFFF", stripe=True, stripe_color="#388E3C", half=True)
    pitch.draw(ax=ax)

    if hotspot_data is not None:
        ax.contourf(
            hotspot_data["x_grid"], hotspot_data["y_grid"],
            hotspot_data["density"], levels=15, cmap="magma", alpha=0.6, zorder=2
        )

    df = player_shots.dropna(subset=["x", "y"])
    goals = df[df.get("is_goal", 0) == 1]
    non_goals = df[df.get("is_goal", 0) == 0]

    if len(non_goals) > 0:
        ax.scatter(non_goals["x"], non_goals["y"], s=50, c=COLORS["no_goal"],
                   alpha=0.6, edgecolors="white", linewidths=0.5, zorder=5)
    if len(goals) > 0:
        ax.scatter(goals["x"], goals["y"], s=120, c=COLORS["goal"],
                   alpha=0.9, edgecolors="white", linewidths=1.0, zorder=6,
                   marker="*")

    ax.set_title(f"{player_name} — Shooting Hotspots",
                 color=COLORS["text"], fontsize=16, fontweight="bold", pad=15)
    fig.patch.set_facecolor(COLORS["dark_bg"])
    plt.tight_layout()
    return fig


def plot_calibration(y_true, y_pred, figsize=(8, 6)):
    """Plot calibration curve: predicted xG bins vs actual goal frequency."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(COLORS["dark_bg"])
    ax.set_facecolor(COLORS["card_bg"])

    prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=10)

    ax.plot(prob_pred, prob_true, "o-", color=COLORS["primary"],
            linewidth=2, markersize=8, label="Our xG Model")
    ax.plot([0, 1], [0, 1], "--", color=COLORS["text_muted"],
            linewidth=1, label="Perfect Calibration")

    ax.set_xlabel("Predicted xG", color=COLORS["text"], fontsize=12)
    ax.set_ylabel("Actual Goal Frequency", color=COLORS["text"], fontsize=12)
    ax.set_title("Calibration Curve", color=COLORS["text"], fontsize=14,
                 fontweight="bold")
    ax.legend(facecolor=COLORS["card_bg"], edgecolor=COLORS["text_muted"],
              labelcolor=COLORS["text"])
    ax.tick_params(colors=COLORS["text"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    return fig


def plot_roc(y_true, y_pred, figsize=(8, 6)):
    """Plot ROC curve with AUC score."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(COLORS["dark_bg"])
    ax.set_facecolor(COLORS["card_bg"])

    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)

    ax.plot(fpr, tpr, color=COLORS["secondary"], linewidth=2,
            label=f"ROC Curve (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=COLORS["text_muted"], linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.15, color=COLORS["secondary"])

    ax.set_xlabel("False Positive Rate", color=COLORS["text"], fontsize=12)
    ax.set_ylabel("True Positive Rate", color=COLORS["text"], fontsize=12)
    ax.set_title("ROC Curve", color=COLORS["text"], fontsize=14, fontweight="bold")
    ax.legend(facecolor=COLORS["card_bg"], edgecolor=COLORS["text_muted"],
              labelcolor=COLORS["text"])
    ax.tick_params(colors=COLORS["text"])
    plt.tight_layout()
    return fig


def plot_radar_chart(p1_stats, p2_stats, p1_name, p2_name, max_vals):
    """
    Plots a Plotly radar chart comparing two players across normalized metrics.
    p1_stats, p2_stats: dictionary of metrics
    max_vals: dictionary of max values for scaling
    """
    categories = list(p1_stats.keys())
    
    # Normalize to [0, 1] for radar chart radius scaling, but we can also
    # let Plotly handle the axes by passing raw values if we use a shared axis,
    # but since scales differ vastly (e.g. Total xG = 15, Conversion = 0.20),
    # normalized scaling is better or setting range per axis (Scatterpolar).
    # Plotly Scatterpolar allows scaling per category if we use multiple polar axes,
    # but the simplest robust way is normalizing data to 0-1 and mapping labels.
    
    norm_p1 = [p1_stats[c] / max_vals[c] if max_vals[c] > 0 else 0 for c in categories]
    norm_p2 = [p2_stats[c] / max_vals[c] if max_vals[c] > 0 else 0 for c in categories]
    
    # Close the loop
    norm_p1.append(norm_p1[0])
    norm_p2.append(norm_p2[0])
    categories.append(categories[0])
    
    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=norm_p1,
        theta=categories,
        fill='toself',
        name=p1_name,
        line=dict(color=COLORS["primary"], width=2),
        fillcolor="rgba(108, 99, 255, 0.4)"
    ))
    fig.add_trace(go.Scatterpolar(
        r=norm_p2,
        theta=categories,
        fill='toself',
        name=p2_name,
        line=dict(color=COLORS["secondary"], width=2),
        fillcolor="rgba(0, 188, 212, 0.4)"
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                showticklabels=False, # Hide normalized 0-1 axis numbers
                gridcolor="rgba(255,255,255,0.2)"
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.2)",
                tickfont=dict(color="white", size=12)
            ),
            bgcolor="#0D1117"
        ),
        showlegend=True,
        template="plotly_dark",
        paper_bgcolor="#0D1117",
        plot_bgcolor="#161B22",
        margin=dict(l=40, r=40, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="center", x=0.5, font=dict(color="white"))
    )
    
    return fig


def plot_feature_importance(importance_series, top_n=15, figsize=(10, 6)):
    """Horizontal bar chart of top feature importances."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(COLORS["dark_bg"])
    ax.set_facecolor(COLORS["card_bg"])

    # Defensive: ensure index is str and values are float
    s = importance_series.copy()
    s.index = s.index.astype(str)
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s.sort_values(ascending=False)

    top = s.head(top_n).sort_values()
    labels = top.index.tolist()
    values = top.values.astype(float)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(labels)))
    ax.barh(labels, values, color=colors, edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Importance", color=COLORS["text"], fontsize=12)
    ax.set_title("Feature Importance (XGBoost)", color=COLORS["text"],
                 fontsize=14, fontweight="bold")
    ax.tick_params(colors=COLORS["text"])
    for label in ax.get_yticklabels():
        label.set_color(COLORS["text"])
    plt.tight_layout()
    return fig

def plot_assist_map_plotly(shots_df, title="Key Passes Map"):
    """
    Plot passes that led to shots on an interactive Plotly pitch.
    Hover shows assister, xA, and actual assist outcome.
    """
    # Only keep shots that have an assisting player and valid assist coordinates
    df = shots_df.dropna(subset=["assisting_player", "assist_x", "assist_y"]).copy()
    
    # Determine goal mask safely
    if "is_goal" in df.columns:
        goal_mask = df["is_goal"].fillna(0).astype(int) == 1
    elif "shot_outcome" in df.columns:
        goal_mask = df["shot_outcome"].fillna("").str.contains("Goal", case=False, na=False)
    else:
        goal_mask = pd.Series(False, index=df.index)

    df["Outcome"] = np.where(goal_mask, "Assist (Goal)", "Key Pass (No Goal)")
    df["Color"] = np.where(goal_mask, COLORS["goal"], COLORS["no_goal"])
    
    # Hover text
    assister_col = df["assisting_player"]
    minute_col = df["minute"] if "minute" in df.columns else "Unknown"
    
    xg_col = None
    for col in ["predicted_xg", "shot_statsbomb_xg"]:
        if col in df.columns:
            xg_col = col
            break
    if xg_col is None:
        df["_xg"] = 0.0
        xg_col = "_xg"
        
    df["hover_text"] = df.apply(
        lambda r: f"<b>{r['assisting_player']}</b><br>"
                  f"Minute: {r.get('minute', 'Unknown')}<br>"
                  f"xA: {r.get(xg_col, 0):.2f}<br>"
                  f"Outcome: {r['Outcome']}",
        axis=1
    )

    fig = go.Figure()
    draw_plotly_pitch(fig, half=False)
    
    # Add passing lines (arrows)
    for i, row in df.iterrows():
        if pd.notnull(row.get("assist_end_x")) and pd.notnull(row.get("assist_end_y")):
            fig.add_trace(go.Scatter(
                x=[row["assist_x"], row["assist_end_x"]],
                y=[row["assist_y"], row["assist_end_y"]],
                mode="lines",
                line=dict(color=row["Color"], width=2, dash="dot"),
                opacity=0.6,
                showlegend=False,
                hoverinfo="skip"
            ))

    # Add points for passes
    for outcome, group in df.groupby("Outcome"):
        fig.add_trace(go.Scatter(
            x=group["assist_x"],
            y=group["assist_y"],
            mode="markers",
            marker=dict(
                color=group["Color"],
                size=10,
                line=dict(color="white", width=1),
                symbol="circle"
            ),
            name=outcome,
            text=group["hover_text"],
            hoverinfo="text"
        ))

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(color="white", size=16)),
        margin=dict(l=0, r=0, t=50, b=0),
        height=450
    )
    
    return fig
