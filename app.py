"""
app.py — Streamlit Dashboard for FIFA World Cup 2026 xG Analytics.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import os, sys, joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (DATA_CACHE_DIR, MODEL_SAVE_PATH, COLORS,
                    POSITION_GROUPS, WC_2026_TEAMS)
from src.spatial_analysis import generate_xg_heatmap, compute_player_hotspots
from src.visualizations import (plot_shot_map_plotly, plot_xg_heatmap,
                                 plot_player_hotspots, plot_calibration,
                                 plot_roc, plot_feature_importance,
                                 plot_radar_chart, draw_plotly_pitch,
                                 plot_assist_map_plotly)

# ──────────────────────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FIFA WC 2026 — xG Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS for premium dark theme
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Oswald:wght@400;600;700&family=Inter:wght@300;400;600;700&display=swap');

    .stApp {
        background: linear-gradient(135deg, #0B0F19 0%, #1A2333 50%, #0B0F19 100%);
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        background: linear-gradient(90deg, #00FFCC 0%, #0066FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 700;
        font-family: 'Oswald', sans-serif;
        text-transform: uppercase;
        letter-spacing: 2px;
        text-align: center;
        padding: 1rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    .metric-card {
        background: rgba(26, 35, 51, 0.8);
        border: 2px dashed rgba(255, 255, 255, 0.2);
        border-radius: 8px;
        padding: 1.5rem;
        text-align: center;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 15px rgba(0, 255, 204, 0.3);
        border-color: rgba(0, 255, 204, 0.6);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        font-family: 'Oswald', sans-serif;
        color: #00FFCC;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #E6EDF3;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .section-header {
        color: #FFFFFF;
        font-family: 'Oswald', sans-serif;
        font-size: 1.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        border-bottom: 2px solid #00FFCC;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1A2333 0%, #0B0F19 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    .stSelectbox label, .stMultiselect label {
        color: #E6EDF3 !important;
        font-family: 'Oswald', sans-serif;
        font-size: 1.1rem;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────────────
def simplify_name(name):
    if not isinstance(name, str) or pd.isna(name):
        return name
    famous = {
        "Lionel Andrés Messi Cuccittini": "Lionel Messi",
        "Neymar da Silva Santos Junior": "Neymar Jr",
        "Kylian Mbappé Lottin": "Kylian Mbappé",
        "Cristiano Ronaldo dos Santos Aveiro": "Cristiano Ronaldo",
        "Vinícius José Paixão de Oliveira Júnior": "Vinícius Jr",
        "Kevin De Bruyne": "Kevin De Bruyne",
        "Bruno Miguel Borges Fernandes": "Bruno Fernandes",
        "Virgil van Dijk": "Virgil van Dijk"
    }
    if name in famous:
        return famous[name]
    parts = name.split()
    if len(parts) <= 2:
        return name
    if len(parts) == 3:
        return f"{parts[0]} {parts[-1]}"
    return f"{parts[0][0]}. {' '.join(parts[-2:])}"

@st.cache_data
def load_data():
    path = os.path.join(DATA_CACHE_DIR, "enriched_shots.parquet")
    if not os.path.exists(path):
        st.error("No data found. Please run `python train_model.py` first.")
        st.stop()
    df = pd.read_parquet(path)
    if 'player' in df.columns:
        df['player'] = df['player'].apply(simplify_name)
    if 'assisting_player' in df.columns:
        df['assisting_player'] = df['assisting_player'].apply(simplify_name)
    return df

@st.cache_data
def load_player_stats():
    path = os.path.join(DATA_CACHE_DIR, "player_match_stats.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if 'player' in df.columns:
        df['player'] = df['player'].apply(simplify_name)
    return df

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_SAVE_PATH):
        st.error("No model found. Please run `python train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_SAVE_PATH)


@st.cache_data
def load_feature_importance():
    path = os.path.join(DATA_CACHE_DIR, "feature_importance.csv")
    if os.path.exists(path):
        s = pd.read_csv(path, index_col=0)
        # The CSV has columns: feature_name, importance_value
        # read_csv with index_col=0 makes feature names the index
        return s.iloc[:, 0] if s.ndim == 2 else s
    return pd.Series(dtype=float)


# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">⚽ FIFA World Cup 2026 — xG Analytics Dashboard</div>',
            unsafe_allow_html=True)
st.markdown('<p style="text-align:center;color:#8B949E;margin-top:-10px;">'
            'Goal Probability Models • Shot Simulator • Playmaker Analysis • GK Analysis • Match Flow • Radar Charts'
            '</p>', unsafe_allow_html=True)

# Load data
df = load_data()
player_stats_df = load_player_stats()
model = load_model()
feat_imp = load_feature_importance()

# Mappings
def get_flag(team_name):
    flags = {
        "Argentina": "🇦🇷", "France": "🇫🇷", "Croatia": "🇭🇷", "Morocco": "🇲🇦",
        "England": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "Netherlands": "🇳🇱", "Portugal": "🇵🇹", "Brazil": "🇧🇷",
        "Spain": "🇪🇸", "Germany": "🇩🇪", "Italy": "🇮🇹", "Belgium": "🇧🇪",
        "Switzerland": "🇨🇭", "USA": "🇺🇸", "Senegal": "🇸🇳", "Japan": "🇯🇵",
        "Barcelona": "🇪🇸", "Real Madrid": "🇪🇸", "Manchester City": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
        "Arsenal": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "Bayern Munich": "🇩🇪", "Paris Saint-Germain": "🇫🇷",
        "Liverpool": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "Chelsea": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "Manchester United": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
        "Juventus": "🇮🇹", "AC Milan": "🇮🇹", "Inter Milan": "🇮🇹", "Bayer Leverkusen": "🇩🇪",
        "Serbia": "🇷🇸", "Australia": "🇦🇺", "Denmark": "🇩🇰", "Tunisia": "🇹🇳"
    }
    return flags.get(team_name, "🏴")

@st.cache_data
def get_match_mapping(dataframe):
    mapping = {"All Matches": "All Matches"}
    if "match_id" in dataframe.columns and "home_team" in dataframe.columns and "away_team" in dataframe.columns:
        for _, row in dataframe.drop_duplicates("match_id").iterrows():
            comp = row.get("competition", "")
            mapping[row["match_id"]] = f"{get_flag(row['home_team'])} {row['home_team']} vs {get_flag(row['away_team'])} {row['away_team']} ({comp})"
    return mapping

match_mapping = get_match_mapping(df)

def format_team(team_name):
    if team_name == "All Teams": return team_name
    return f"{get_flag(team_name)} {team_name}"

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar Filters
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎯 Filters")

    # Team filter
    all_teams = sorted(df["team"].dropna().unique().tolist())
    selected_team = st.selectbox("Select Team", ["All Teams"] + all_teams,
                                  format_func=format_team, index=0, key="team_filter")

    # Position filter (Strikers vs Midfielders vs Defenders)
    selected_position = st.selectbox(
        "Position Group",
        ["All Positions", "Striker", "Midfielder", "Defender", "Goalkeeper"],
        index=0, key="position_filter"
    )

    # Competition filter
    all_comps = sorted(df["competition"].dropna().unique().tolist())
    selected_comp = st.selectbox("Competition", ["All"] + all_comps,
                                  index=0, key="comp_filter")

    # Shot type filters
    st.markdown("### ⚙️ Shot Filters")
    show_headers = st.checkbox("Headers Only", value=False)
    show_open_play = st.checkbox("Open Play Only", value=False)
    show_penalties = st.checkbox("Include Penalties", value=True)

    st.markdown("---")
    st.markdown("### 📊 Data Summary")
    st.markdown(f"**Total Shots:** {len(df):,}")
    if "is_goal" in df.columns:
        st.markdown(f"**Total Goals:** {int(df['is_goal'].sum()):,}")
    st.markdown(f"**Teams:** {df['team'].nunique()}")
    st.markdown(f"**Competitions:** {df['competition'].nunique()}")

    st.markdown("---")
    st.markdown('<p style="color:#8B949E;font-size:0.75rem;">'
                'Data: StatsBomb Open Data<br>'
                'Model: XGBoost with Platt Calibration</p>',
                unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Apply Filters
# ──────────────────────────────────────────────────────────────────────────────
mask = pd.Series(True, index=df.index)

if selected_team != "All Teams":
    mask &= (df["team"] == selected_team)
if selected_comp != "All":
    mask &= (df["competition"] == selected_comp)

# Position filter: match player positions from StatsBomb data
if selected_position != "All Positions":
    pos_tags = POSITION_GROUPS.get(selected_position, [])
    if "position" in df.columns:
        pattern = "|".join(pos_tags)
        mask &= df["position"].fillna("").str.contains(pattern, case=False, na=False)
    else:
        # Heuristic: headers are more common from defenders/midfielders;
        # penalty-area shots are more likely from strikers
        if selected_position == "Striker":
            mask &= ((df["x"] >= 102) | (df.get("is_penalty", pd.Series(0, index=df.index)) == 1))
        elif selected_position == "Midfielder":
            mask &= ((df["x"] >= 80) & (df["x"] < 102))
        elif selected_position == "Defender":
            mask &= (df["x"] < 95)

if show_headers and "is_header" in df.columns:
    mask &= (df["is_header"] == 1)
if show_open_play and "is_open_play" in df.columns:
    mask &= (df["is_open_play"] == 1)
if not show_penalties and "is_penalty" in df.columns:
    mask &= (df["is_penalty"] == 0)

filtered = df[mask].copy()

# ──────────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📋 Team Overview", "🎯 Player Deep Dive", "🧤 Goalkeeper Rating", 
    "⏱️ Match Replay", "🎮 Shot Simulator",
    "🔥 Scoring Zones", "📈 Model Accuracy", "🎉 Fun & Games"
])

# ── Tab 1: Team Overview ──
with tab1:
    st.info("ℹ️ **Team Overview**: Summarizes the selected team's overall attacking performance. The **Shot Map** shows where shots were taken, while **Top Playmakers** identifies players who create the highest quality chances (Expected Assists).")
    st.markdown('<div class="section-header">Team Shot Analysis</div>',
                unsafe_allow_html=True)

    if len(filtered) == 0:
        st.warning("No shots match current filters.")
    else:
        # Metric cards
        goals = filtered["is_goal"].sum() if "is_goal" in filtered.columns else 0
        total = len(filtered)
        avg_xg = filtered["predicted_xg"].mean() if "predicted_xg" in filtered.columns else 0
        total_xg = filtered["predicted_xg"].sum() if "predicted_xg" in filtered.columns else 0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{total}</div>'
                        f'<div class="metric-label">Total Shots</div></div>',
                        unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{goals}</div>'
                        f'<div class="metric-label">Goals Scored</div></div>',
                        unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{total_xg:.1f}</div>'
                        f'<div class="metric-label">Total Goal Probability (xG)</div></div>',
                        unsafe_allow_html=True)
        with c4:
            diff = goals - total_xg
            sign = "+" if diff >= 0 else ""
            st.markdown(f'<div class="metric-card"><div class="metric-value">{sign}{diff:.1f}</div>'
                        f'<div class="metric-label">Goals - Expected</div></div>',
                        unsafe_allow_html=True)

        # Shot Map
        st.markdown('<div class="section-header">Interactive Shot Map</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#8B949E;font-size:0.85rem;">Narrow down by competition, then match, then player to focus the map.</p>', unsafe_allow_html=True)
        
        map_fc1, map_fc2, map_fc3 = st.columns(3)
        with map_fc1:
            map_comps = ["All Competitions"] + sorted(filtered["competition"].dropna().unique().tolist())
            map_comp = st.selectbox("🏆 Competition", map_comps, key="map_comp")
        map_pool = filtered.copy()
        if map_comp != "All Competitions":
            map_pool = map_pool[map_pool["competition"] == map_comp]
        with map_fc2:
            map_match_ids = ["All Matches"] + list(map_pool["match_id"].unique())
            map_match = st.selectbox("🏟️ Match", map_match_ids, format_func=lambda x: match_mapping.get(x, str(x)), key="map_match")
        with map_fc3:
            # Player list cascades from match selection (if a match is picked, only show players in that match)
            if map_match != "All Matches":
                map_player_pool = map_pool[map_pool["match_id"] == map_match]
            else:
                map_player_pool = map_pool
            player_opts = ["All Players"] + sorted(map_player_pool["player"].dropna().unique().tolist())
            map_player = st.selectbox("🏃 Player", player_opts, key="map_player")
            
        map_filtered = map_pool.copy()
        if map_match != "All Matches":
            map_filtered = map_filtered[map_filtered["match_id"] == map_match]
        if map_player != "All Players":
            map_filtered = map_filtered[map_filtered["player"] == map_player]

        title = f"Shot Map — {selected_team}" if selected_team != "All Teams" else "All Shots"
        if map_player != "All Players": title += f" ({map_player})"
            
        fig = plot_shot_map_plotly(map_filtered, title=title)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("ℹ️ **How to read this chart**: This map plots the physical location of every shot taken. The size of the marker represents the Goal Probability (xG), which is calculated by the model based on shot distance, angle, and defensive pressure. Green stars are goals.")

        # Top scorers table
        if "player" in filtered.columns and "is_goal" in filtered.columns:
            st.markdown('<div class="section-header">Top Scorers (xG vs Actual)</div>',
                        unsafe_allow_html=True)
            player_stats = filtered.groupby("player").agg(
                shots=("is_goal", "count"),
                goals=("is_goal", "sum"),
                total_xg=("predicted_xg", "sum"),
                avg_xg=("predicted_xg", "mean"),
            ).reset_index()
            player_stats["xG_diff"] = player_stats["goals"] - player_stats["total_xg"]
            player_stats = player_stats.sort_values("goals", ascending=False).head(15)
            player_stats.columns = ["Player", "Shots", "Goals", "Total Goal Probability (xG)",
                                    "Avg Goal Prob/Shot", "Goals - Expected"]
            st.dataframe(player_stats.style.format({
                "Total Goal Probability (xG)": "{:.2f}", "Avg Goal Prob/Shot": "{:.3f}",
                "Goals - Expected": "{:+.2f}"
            }), use_container_width=True, hide_index=True)

            # Top Playmakers (xA)
            if "assisting_player" in filtered.columns:
                st.markdown('<div class="section-header">🎯 Top Playmakers — Chance Creation (xA)</div>',
                            unsafe_allow_html=True)
                st.markdown('<p style="color:#8B949E;font-size:0.85rem;">xA = the xG of the shot created by the assist pass. '
                            'High xA means the player creates high-quality chances.</p>', unsafe_allow_html=True)
                xa_df = filtered.dropna(subset=["assisting_player"]).groupby("assisting_player").agg(
                    Key_Passes=("predicted_xg", "count"),
                    Total_xA=("predicted_xg", "sum"),
                    Avg_xA=("predicted_xg", "mean"),
                    Assists=("is_goal", "sum")
                ).reset_index()
                xa_df["xA_Diff"] = xa_df["Assists"] - xa_df["Total_xA"]
                xa_df = xa_df.sort_values("Total_xA", ascending=False).head(15)

                # xA bar chart
                xa_plot = xa_df.head(10).sort_values("Total_xA")
                fig_xa = go.Figure()
                fig_xa.add_trace(go.Bar(
                    y=xa_plot["assisting_player"], x=xa_plot["Total_xA"],
                    orientation="h", name="Total xA (Chance Creation)",
                    marker_color=COLORS["primary"], opacity=0.85,
                    text=xa_plot["Total_xA"].apply(lambda v: f"{v:.2f}"),
                    textposition="outside", textfont=dict(color="white")
                ))
                fig_xa.add_trace(go.Bar(
                    y=xa_plot["assisting_player"], x=xa_plot["Assists"],
                    orientation="h", name="Actual Assists",
                    marker_color=COLORS["secondary"], opacity=0.85
                ))
                fig_xa.update_layout(
                    barmode="group", template="plotly_dark",
                    paper_bgcolor="#0B0F19", plot_bgcolor="#1A2333",
                    xaxis_title="Value", yaxis_title="",
                    height=max(350, len(xa_plot) * 35), font=dict(family="Inter"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                    margin=dict(l=10, r=40, t=40, b=30)
                )
                st.plotly_chart(fig_xa, use_container_width=True)
                st.caption("ℹ️ **How to read this chart**: Total xA (Chance Creation) is the sum of the Goal Probability of all shots that immediately followed the player's passes. If Actual Assists is lower than Total xA, the player's teammates missed good chances.")

                # Data table
                xa_display = xa_df.rename(columns={"assisting_player": "Player", "Key_Passes": "Key Passes",
                                                    "Total_xA": "Total xA (Chance Creation)", "Avg_xA": "Avg xA/Pass",
                                                    "Assists": "Actual Assists", "xA_Diff": "Assists − xA"})
                st.dataframe(xa_display.style.format({
                    "Total xA (Chance Creation)": "{:.2f}", "Avg xA/Pass": "{:.3f}", "Assists − xA": "{:+.2f}"
                }), use_container_width=True, hide_index=True)
                
                # Assist Map
                st.markdown('<div class="section-header" style="margin-top: 30px;">Key Passes & Assists Pitch Map</div>',
                            unsafe_allow_html=True)
                st.markdown('<p style="color:#8B949E;font-size:0.85rem;">Use the dropdowns below to focus on a specific match or playmaker.</p>', unsafe_allow_html=True)
                
                ast_fc1, ast_fc2, ast_fc3 = st.columns(3)
                with ast_fc1:
                    ast_comps = ["All Competitions"] + sorted(filtered["competition"].dropna().unique().tolist())
                    ast_comp = st.selectbox("🏆 Competition", ast_comps, key="ast_comp")
                ast_pool = filtered.copy()
                if ast_comp != "All Competitions":
                    ast_pool = ast_pool[ast_pool["competition"] == ast_comp]
                with ast_fc2:
                    ast_match_ids = ["All Matches"] + list(ast_pool["match_id"].unique())
                    ast_match = st.selectbox("🏟️ Match", ast_match_ids, format_func=lambda x: match_mapping.get(x, str(x)), key="ast_match")
                with ast_fc3:
                    # Playmaker list cascades from match selection
                    if ast_match != "All Matches":
                        ast_player_pool = ast_pool[ast_pool["match_id"] == ast_match]
                    else:
                        ast_player_pool = ast_pool
                    ast_player_opts = ["All Playmakers"] + sorted(ast_player_pool["assisting_player"].dropna().unique().tolist())
                    ast_player = st.selectbox("🏃 Playmaker", ast_player_opts, key="ast_player")
                
                ast_filtered = ast_pool.copy()
                if ast_match != "All Matches":
                    ast_filtered = ast_filtered[ast_filtered["match_id"] == ast_match]
                if ast_player != "All Playmakers":
                    ast_filtered = ast_filtered[ast_filtered["assisting_player"] == ast_player]
                    
                fig_assist_map = plot_assist_map_plotly(ast_filtered)
                st.plotly_chart(fig_assist_map, use_container_width=True)
                st.caption("ℹ️ **How to read this chart**: Dotted lines show the exact trajectory of passes that led to a shot. A red line means the resulting shot missed; a green line means it was a goal (Actual Assist).")

            # Shot outcome distribution chart (Plotly)
            st.markdown('<div class="section-header">Shot Outcome Distribution</div>',
                        unsafe_allow_html=True)
            if "shot_outcome" in filtered.columns:
                outcome_counts = filtered["shot_outcome"].value_counts().reset_index()
                outcome_counts.columns = ["Outcome", "Count"]
                fig_outcome = px.bar(
                    outcome_counts, x="Outcome", y="Count",
                    color="Outcome",
                    color_discrete_sequence=["#6C63FF", "#00E676", "#FF5252",
                                              "#FFD740", "#448AFF", "#E040FB"],
                    template="plotly_dark",
                    title="Shot Outcomes"
                )
                fig_outcome.update_layout(
                    paper_bgcolor="#0B0F19", plot_bgcolor="#1A2333",
                    font=dict(family="Inter"), showlegend=False
                )
                st.plotly_chart(fig_outcome, use_container_width=True)

# ── Tab 2: Player Deep Dive ──
with tab2:
    st.info("ℹ️ **Player Deep Dive**: Search for any player to see their personal shot map, scoring hotspots, and shot-by-shot timeline. Use the **Head-to-Head Radar** at the bottom to compare two players side-by-side across 7 key metrics.")
    st.markdown('<div class="section-header">Individual Player Analysis</div>',
                unsafe_allow_html=True)

    if "player" not in filtered.columns or len(filtered) == 0:
        st.warning("No player data available.")
    else:
        # Enhanced player search with team filter
        srch_c1, srch_c2 = st.columns(2)
        with srch_c1:
            p_teams = ["All Teams"] + sorted(filtered["team"].dropna().unique().tolist())
            p_team = st.selectbox("🏳️ Filter by Team", p_teams, format_func=format_team, key="p_team_filter")
        p_pool = filtered if p_team == "All Teams" else filtered[filtered["team"] == p_team]
        players = sorted(p_pool["player"].dropna().unique().tolist())
        with srch_c2:
            selected_player = st.selectbox("🏃 Select Player", players, key="player_sel")

        player_df = filtered[filtered["player"] == selected_player]

        if len(player_df) > 0:
            # Player metrics
            p1, p2, p3, p4 = st.columns(4)
            pg = player_df["is_goal"].sum() if "is_goal" in player_df.columns else 0
            pxg = player_df["predicted_xg"].sum() if "predicted_xg" in player_df.columns else 0
            with p1:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{len(player_df)}</div>'
                            f'<div class="metric-label">Shots</div></div>', unsafe_allow_html=True)
            with p2:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{pg}</div>'
                            f'<div class="metric-label">Goals</div></div>', unsafe_allow_html=True)
            with p3:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{pxg:.2f}</div>'
                            f'<div class="metric-label">Total Goal Probability (xG)</div></div>', unsafe_allow_html=True)
            with p4:
                diff = pg - pxg
                sign = "+" if diff >= 0 else ""
                st.markdown(f'<div class="metric-card"><div class="metric-value">{sign}{diff:.2f}</div>'
                            f'<div class="metric-label">Goals - Expected</div></div>', unsafe_allow_html=True)

            # Player shot map
            st.markdown("<br>", unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                fig = plot_shot_map_plotly(player_df, title=f"{selected_player} — Shots")
                st.plotly_chart(fig, use_container_width=True)

            with col_b:
                # Hotspot
                hotspot = compute_player_hotspots(player_df)
                fig_hs = plot_player_hotspots(hotspot, player_df, selected_player)
                st.pyplot(fig_hs, use_container_width=True)
                plt.close(fig_hs)

            # Shot-by-shot timeline
            if "predicted_xg" in player_df.columns and "minute" in player_df.columns:
                st.markdown('<div class="section-header">Shot-by-Shot Timeline</div>',
                            unsafe_allow_html=True)
                plot_df = player_df.copy()
                if "shot_outcome" in plot_df.columns:
                    plot_df["outcome"] = plot_df["shot_outcome"].fillna("Unknown").astype(str)
                else:
                    plot_df["outcome"] = plot_df["is_goal"].map({1: "Goal", 0: "No Goal"}).fillna("Unknown")

                plot_df = plot_df.dropna(subset=["predicted_xg", "minute"])
                if len(plot_df) > 0:
                    fig_timeline = px.scatter(
                        plot_df, x="minute", y="predicted_xg",
                        color="outcome",
                        size=plot_df["predicted_xg"].clip(lower=0.01),
                        hover_data=["competition"],
                        title=f"{selected_player} — Goal Probability per Shot",
                        template="plotly_dark",
                        labels={"predicted_xg": "Goal Probability", "minute": "Minute"},
                        color_discrete_sequence=["#FF5252", "#00E676", "#FFD740",
                                                  "#448AFF", "#E040FB"]
                    )
                    fig_timeline.update_layout(
                        paper_bgcolor="#0B0F19", plot_bgcolor="#1A2333",
                        font=dict(family="Inter")
                    )
                    st.plotly_chart(fig_timeline, use_container_width=True)
                    st.caption("ℹ️ **How to read this chart**: Each dot is a shot. The higher the dot, the better the chance of scoring. Bigger dots = higher goal probability. Green dots = goals scored.")

            # Radar Chart Comparison
            st.markdown('<div class="section-header">🆚 Head-to-Head Player Comparison</div>', unsafe_allow_html=True)
            st.markdown('<p style="color:#8B949E;font-size:0.85rem;">Compare this player against any other player across all teams and competitions.</p>', unsafe_allow_html=True)
            all_players_for_compare = sorted(filtered["player"].dropna().unique().tolist())
            player2 = st.selectbox("Compare with:", ["None"] + all_players_for_compare, key="p2_sel")
            if player2 != "None" and player2 != selected_player:
                p2_df = filtered[filtered["player"] == player2]

                def get_comparison_stats(pdf):
                    goals = int(pdf["is_goal"].sum()) if "is_goal" in pdf.columns else 0
                    xg = pdf["predicted_xg"].sum() if "predicted_xg" in pdf.columns else 0
                    shots = len(pdf)
                    conv = (goals / shots * 100) if shots > 0 else 0
                    avg_xg = pdf["predicted_xg"].mean() if "predicted_xg" in pdf.columns else 0
                    dist = pdf["distance"].mean() if "distance" in pdf.columns else 0
                    headers = int(pdf["is_header"].sum()) if "is_header" in pdf.columns else 0
                    header_pct = (headers / shots * 100) if shots > 0 else 0
                    on_target = int(pdf[pdf["shot_outcome"].isin(["Goal", "Saved"])].shape[0]) if "shot_outcome" in pdf.columns else 0
                    on_target_pct = (on_target / shots * 100) if shots > 0 else 0
                    return {
                        "Total Goal Probability (xG)": round(xg, 2), "Goals": goals, "Shots": shots,
                        "Conversion %": round(conv, 1), "xG/Shot": round(avg_xg, 3),
                        "Avg Distance": round(dist, 1), "Headers %": round(header_pct, 1),
                        "On Target %": round(on_target_pct, 1)
                    }

                p1_s = get_comparison_stats(player_df)
                p2_s = get_comparison_stats(p2_df)

                # Side-by-side stat cards
                rc1, rc2 = st.columns(2)
                for col_w, pname, pstats, color in [(rc1, selected_player, p1_s, COLORS["primary"]),
                                                      (rc2, player2, p2_s, COLORS["secondary"])]:
                    with col_w:
                        st.markdown(f'<div style="text-align:center;color:{color};font-weight:700;font-size:1.1rem;">{pname}</div>', unsafe_allow_html=True)
                        stat_html = " | ".join([f"<b>{k}:</b> {v}" for k, v in pstats.items()])
                        st.markdown(f'<p style="color:#8B949E;font-size:0.8rem;text-align:center;">{stat_html}</p>', unsafe_allow_html=True)

                # Radar chart
                radar_keys = ["Total Goal Probability (xG)", "Goals", "Shots", "Conversion %", "xG/Shot", "Avg Distance", "On Target %"]
                p1_radar = {k: p1_s[k] for k in radar_keys}
                p2_radar = {k: p2_s[k] for k in radar_keys}
                max_v = {k: max(p1_radar[k], p2_radar[k], 0.001) for k in radar_keys}
                fig_radar = plot_radar_chart(p1_radar, p2_radar, selected_player, player2, max_v)
                fig_radar.update_layout(height=450)
                st.plotly_chart(fig_radar, use_container_width=True)
                st.caption("ℹ️ **How to read this chart**: This compares two players across multiple metrics. The outer edge represents the highest value between the two players for each specific metric, allowing you to easily see who has the edge in different areas of performance.")

# ── Tab 3: Goalkeepers (PSxG) ──
with tab3:
    st.info("ℹ️ **Goalkeeper Analysis**: Evaluates goalkeepers using Post-Shot xG (PSxG). If a keeper's 'Goals Prevented' is positive, they are saving more shots than the average keeper would against the exact same shot trajectories.")
    st.markdown('<div class="section-header">🧤 Goalkeeper Analysis — Shot Difficulty (PSxG)</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E;">PSxG evaluates how saveable each shot was based on its trajectory and end location. '
                'Positive "Goals Prevented" means the defence/GK saved more than expected.</p>', unsafe_allow_html=True)

    psxg_data = filtered.dropna(subset=["predicted_psxg"]) if "predicted_psxg" in filtered.columns else pd.DataFrame()

    if len(psxg_data) > 0 and "home_team" in filtered.columns and "away_team" in filtered.columns:
        def get_defending_team(row):
            if row["team"] == row.get("home_team", ""): return row.get("away_team", "Opponent")
            return row.get("home_team", "Opponent")

        psxg_data = psxg_data.copy()
        psxg_data["defending_team"] = psxg_data.apply(get_defending_team, axis=1)

        gk_df = psxg_data.groupby("defending_team").agg(
            Shots_Faced=("is_goal", "count"),
            PSxG_Faced=("predicted_psxg", "sum"),
            Goals_Conceded=("is_goal", "sum")
        ).reset_index()
        gk_df["Goals_Prevented"] = gk_df["PSxG_Faced"] - gk_df["Goals_Conceded"]
        gk_df["Save_Pct"] = ((gk_df["Shots_Faced"] - gk_df["Goals_Conceded"]) / gk_df["Shots_Faced"] * 100).round(1)
        gk_df = gk_df.sort_values("Goals_Prevented", ascending=False)

        # Metric cards — best & worst
        gk_top = gk_df.head(3)
        gk_bot = gk_df.tail(3)
        gk1, gk2, gk3 = st.columns(3)
        for col_w, row_w in zip([gk1, gk2, gk3], gk_top.itertuples()):
            sign = "+" if row_w.Goals_Prevented >= 0 else ""
            with col_w:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{sign}{row_w.Goals_Prevented:.1f}</div>'
                            f'<div class="metric-label">{row_w.defending_team}<br>Goals Prevented</div></div>', unsafe_allow_html=True)

        # Bar chart — Goals Prevented
        st.markdown('<div class="section-header">Goals Prevented by Team</div>', unsafe_allow_html=True)
        gk_plot = gk_df.head(20).sort_values("Goals_Prevented")
        bar_colors = [COLORS["goal"] if v >= 0 else COLORS["no_goal"] for v in gk_plot["Goals_Prevented"]]
        fig_gk = go.Figure(go.Bar(
            y=gk_plot["defending_team"], x=gk_plot["Goals_Prevented"],
            orientation="h", marker_color=bar_colors,
            text=gk_plot["Goals_Prevented"].apply(lambda v: f"{v:+.1f}"),
            textposition="outside", textfont=dict(color="white")
        ))
        fig_gk.update_layout(
            template="plotly_dark", paper_bgcolor="#0B0F19", plot_bgcolor="#1A2333",
            xaxis_title="Goals Prevented (PSxG − Goals Conceded)", yaxis_title="",
            height=max(400, len(gk_plot) * 28), font=dict(family="Inter"),
            margin=dict(l=10, r=40, t=10, b=40)
        )
        st.plotly_chart(fig_gk, use_container_width=True)

        # Scatter: PSxG Faced vs Goals Conceded
        st.markdown('<div class="section-header">PSxG Faced vs Goals Conceded</div>', unsafe_allow_html=True)
        fig_scatter = px.scatter(
            gk_df, x="PSxG_Faced", y="Goals_Conceded", text="defending_team",
            size="Shots_Faced", color="Goals_Prevented",
            color_continuous_scale=["#FF5252", "#FFD740", "#00E676"],
            template="plotly_dark",
            labels={"PSxG_Faced": "Total PSxG Faced", "Goals_Conceded": "Actual Goals Conceded",
                    "Goals_Prevented": "Goals Prevented"}
        )
        max_val = max(gk_df["PSxG_Faced"].max(), gk_df["Goals_Conceded"].max(), 1)
        fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                              line=dict(dash="dash", color="#8B949E", width=1))
        fig_scatter.update_traces(textposition="top center", textfont=dict(size=10))
        fig_scatter.update_layout(paper_bgcolor="#0B0F19", plot_bgcolor="#1A2333",
                                  font=dict(family="Inter"), height=500)
        fig_scatter.add_annotation(x=max_val*0.8, y=max_val*0.6, text="Above line = Underperforming GK",
                                   showarrow=False, font=dict(color="#FF5252", size=11))
        fig_scatter.add_annotation(x=max_val*0.4, y=max_val*0.7, text="Below line = Strong GK",
                                   showarrow=False, font=dict(color="#00E676", size=11))
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.caption("ℹ️ **How to read this chart**: Compares the difficulty of shots a goalkeeper faced (PSxG Faced) against how many goals they actually conceded. Goalkeepers below the dashed line saved more goals than expected based on the shot trajectories.")

        # Data table
        st.markdown('<div class="section-header">Full Data Table</div>', unsafe_allow_html=True)
        display_gk = gk_df.rename(columns={"defending_team": "Team", "Shots_Faced": "Shots on Target Faced",
                                             "PSxG_Faced": "PSxG Faced", "Goals_Conceded": "Goals Conceded",
                                             "Goals_Prevented": "Goals Prevented", "Save_Pct": "Save %"})
        st.dataframe(display_gk.style.format({"PSxG Faced": "{:.2f}", "Goals Prevented": "{:+.2f}", "Save %": "{:.1f}"}),
                     use_container_width=True, hide_index=True)
    else:
        st.info("PSxG data not available. Ensure the PSxG model has been trained (`python train_model.py`).")

# ── Tab 4: Match Flow ──
with tab4:
    st.info("ℹ️ **Match Game Flow**: Visualizes the momentum of a single match. The step-chart shows cumulative xG over 90 minutes, with star markers indicating exactly when goals were scored.")
    st.markdown('<div class="section-header">Match Game Flow</div>', unsafe_allow_html=True)
    if "match_id" in filtered.columns and "home_team" in filtered.columns:
        match_ids = filtered["match_id"].unique()
        if len(match_ids) > 0:
            # Cascading filter: Competition → Match
            mf_c1, mf_c2 = st.columns(2)
            with mf_c1:
                mf_comps = sorted(filtered["competition"].dropna().unique().tolist())
                mf_comp = st.selectbox("🏆 Competition", mf_comps, key="mf_comp")
            mf_pool = filtered[filtered["competition"] == mf_comp]
            with mf_c2:
                mf_match_ids = list(mf_pool["match_id"].unique())
                sel_m = st.selectbox("🏟️ Match", mf_match_ids, format_func=lambda x: match_mapping.get(x, str(x)), key="match_sel")

            m_df = filtered[filtered["match_id"] == sel_m].sort_values("minute").copy()
            sel_m_label = match_mapping.get(sel_m, str(sel_m))
            teams = m_df["team"].unique().tolist()
            team_colors = {teams[0]: COLORS["primary"], teams[min(1, len(teams)-1)]: COLORS["secondary"]}

            # Score summary cards
            sc1, sc2, sc3 = st.columns([2, 1, 2])
            for idx, (col_w, team_name) in enumerate(zip([sc1, sc3], teams[:2])):
                t_data = m_df[m_df["team"] == team_name]
                t_goals = int(t_data["is_goal"].sum()) if "is_goal" in t_data.columns else 0
                t_xg = t_data["predicted_xg"].sum()
                with col_w:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{t_goals}</div>'
                                f'<div class="metric-label">{get_flag(team_name)} {team_name}<br>Goal Prob: {t_xg:.2f}</div></div>', unsafe_allow_html=True)
            with sc2:
                st.markdown('<div style="text-align:center;padding-top:1.5rem;"><span style="font-size:2rem;color:#8B949E;">vs</span></div>', unsafe_allow_html=True)

            # Cumulative xG timeline
            fig_mf = go.Figure()
            for team in teams:
                t_df = m_df[m_df["team"] == team].copy()
                t_df["cum_xg"] = t_df["predicted_xg"].cumsum()
                color = team_colors.get(team, "#FFD740")
                fig_mf.add_trace(go.Scatter(
                    x=t_df["minute"], y=t_df["cum_xg"],
                    mode='lines+markers', name=f"{get_flag(team)} {team}", line_shape='hv',
                    line=dict(color=color, width=3),
                    marker=dict(size=8, color=color, line=dict(width=1, color="white")),
                    hovertemplate="%{x}'  —  Cumulative Goal Prob: %{y:.2f}<extra>" + team + "</extra>"
                ))
                # Mark goals with star annotations
                goals_df = t_df[t_df["is_goal"] == 1] if "is_goal" in t_df.columns else pd.DataFrame()
                if len(goals_df) > 0:
                    fig_mf.add_trace(go.Scatter(
                        x=goals_df["minute"], y=goals_df["cum_xg"],
                        mode="markers", marker=dict(symbol="star", size=18, color=COLORS["goal"],
                                                     line=dict(width=1.5, color="white")),
                        name=f"{team} Goals", showlegend=False,
                        hovertemplate="⚽ GOAL! %{x}'<br>Scorer: " +
                            goals_df["player"].fillna("Unknown").values + "<extra></extra>"
                    ))

            # Halftime & fulltime lines
            fig_mf.add_vline(x=45, line_dash="dot", line_color="#8B949E", line_width=1,
                             annotation_text="HT", annotation_font_color="#8B949E")
            fig_mf.add_vline(x=90, line_dash="dot", line_color="#8B949E", line_width=1,
                             annotation_text="FT", annotation_font_color="#8B949E")
            max_minute = max(m_df["minute"].max(), 90) + 5
            fig_mf.update_layout(
                title=dict(text="Cumulative Goal Probability — Game Flow", font=dict(color="white", size=20, family="Inter")),
                xaxis_title="Minute", yaxis_title="Cumulative Goal Probability",
                xaxis=dict(range=[0, max_minute], dtick=15),
                template="plotly_dark", plot_bgcolor="#1A2333", paper_bgcolor="#0B0F19",
                hovermode="x unified", height=500, font=dict(family="Inter"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_mf, use_container_width=True)
            st.caption("ℹ️ **How to read this chart**: Shows the attacking momentum of the match. The lines go up based on the Goal Probability of each shot taken. The ⭐ stars show exactly when goals were scored. A team with a high line but no stars underperformed their created chances.")

            # Match shot map
            st.markdown('<div class="section-header">Match Shot Map</div>', unsafe_allow_html=True)
            fig_match_shots = plot_shot_map_plotly(m_df, title=sel_m_label)
            st.plotly_chart(fig_match_shots, use_container_width=True)
    else:
        st.info("No match metadata available.")

# ── Tab 5: What-If Simulator ──
with tab5:
    st.info("ℹ️ **What-If Simulator**: An interactive playground. Click anywhere on the pitch and adjust the scenario toggles (e.g., Header, Counter-Attack) to see how the Machine Learning model predicts the chance of scoring in real-time.")
    st.markdown('<div class="section-header">🎮 Interactive "What-If" Shot Simulator</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E;">Click anywhere on the pitch to place a shot, then tweak the scenario toggles. '
                'The xG model predicts the goal probability in real-time.</p>', unsafe_allow_html=True)

    sim_col1, sim_col2 = st.columns([3, 2])

    with sim_col2:
        st.markdown("#### ⚙️ Scenario Controls")
        sim_x = st.slider("📍 Shot X (along pitch)", 60.0, 119.0, 105.0, 0.5, key="sim_x")
        sim_y = st.slider("📍 Shot Y (across pitch)", 1.0, 79.0, 40.0, 0.5, key="sim_y")
        st.markdown("---")
        sim_header = st.toggle("🗣️ Header", False, key="sim_head")
        sim_counter = st.toggle("⚡ Counter-Attack", False, key="sim_counter")
        sim_pressure = st.toggle("💪 Under Pressure", False, key="sim_press")
        sim_pref = st.toggle("🦶 Preferred Foot", True, key="sim_pref")
        sim_volley = st.toggle("🌀 Volley", False, key="sim_volley")
        sim_defenders = st.select_slider("🛡️ Defenders in Cone", options=[0,1,2,3,4,5], value=1, key="sim_def")
        sim_gk_off = st.toggle("🧤 GK Off Line", False, key="sim_gk")

    with sim_col1:
        try:
            from src.feature_engineering import compute_distance, compute_angle
            model_path = os.path.join(os.path.dirname(__file__), "data", "xg_model.joblib")
            if os.path.exists(model_path):
                sim_model = joblib.load(model_path)
                dist = compute_distance(sim_x, sim_y)
                ang = compute_angle(sim_x, sim_y)
                is_central = 1 if abs(sim_y - 40) < 8 else 0
                gk_dist = 6.0 if sim_gk_off else 2.0

                dist_left = np.sqrt((120 - sim_x)**2 + (36 - sim_y)**2)
                dist_right = np.sqrt((120 - sim_x)**2 + (44 - sim_y)**2)

                sim_df = pd.DataFrame([{
                    "distance": dist, "angle": ang,
                    "distance_to_near_post": min(dist_left, dist_right),
                    "is_central": is_central, "is_header": int(sim_header),
                    "is_right_foot": 0 if sim_header else 1,
                    "is_left_foot": 0,
                    "is_preferred_foot": int(sim_pref),
                    "is_volley": int(sim_volley), "is_half_volley": 0, "is_lob": 0,
                    "is_open_play": 1, "is_from_corner": 0,
                    "is_from_counter": int(sim_counter),
                    "is_free_kick": 0, "is_penalty": 0,
                    "under_pressure": int(sim_pressure),
                    "num_defenders_in_cone": sim_defenders,
                    "gk_distance": gk_dist,
                }])
                expected_cols = sim_model.feature_names_in_ if hasattr(sim_model, 'feature_names_in_') else sim_df.columns
                for col in expected_cols:
                    if col not in sim_df.columns:
                        sim_df[col] = 0
                sim_df = sim_df[expected_cols]
                prob = sim_model.predict_proba(sim_df)[0, 1]

                # Draw pitch with shot marker
                fig_sim = go.Figure()
                # Line from shot to goal center
                fig_sim.add_trace(go.Scatter(
                    x=[sim_x, 120], y=[sim_y, 40], mode="lines",
                    line=dict(color="rgba(255,215,64,0.5)", width=2, dash="dash"),
                    showlegend=False, hoverinfo="skip"
                ))
                # Shot cone lines to posts
                fig_sim.add_trace(go.Scatter(
                    x=[sim_x, 120, 120, sim_x], y=[sim_y, 36, 44, sim_y],
                    mode="lines", fill="toself",
                    fillcolor="rgba(108,99,255,0.12)", line=dict(color="rgba(108,99,255,0.3)", width=1),
                    showlegend=False, hoverinfo="skip"
                ))
                # Ball marker
                xg_color = "#00E676" if prob > 0.3 else ("#FFD740" if prob > 0.1 else "#FF5252")
                fig_sim.add_trace(go.Scatter(
                    x=[sim_x], y=[sim_y], mode="markers+text",
                    marker=dict(size=22, color=xg_color, line=dict(width=2, color="white"), symbol="circle"),
                    text=[f"xG: {prob:.1%}"], textposition="top center",
                    textfont=dict(color="white", size=14, family="Inter"),
                    name="Shot Location", hoverinfo="text",
                    hovertext=f"x={sim_x:.1f}, y={sim_y:.1f}<br>Distance: {dist:.1f}yd<br>Angle: {np.degrees(ang):.1f}°"
                ))
                fig_sim = draw_plotly_pitch(fig_sim, half=True)
                fig_sim.update_layout(height=500, title=dict(text="Shot Placement", font=dict(color="white", size=18, family="Inter")))
                st.plotly_chart(fig_sim, use_container_width=True)

                # Gauge below pitch
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prob * 100,
                    title={'text': "Goal Probability (%)", 'font': {'color': 'white', 'size': 16}},
                    number={'font': {'color': 'white', 'size': 36}, 'valueformat': ".1f", 'suffix': '%'},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': "white", 'tickfont': {'color': 'white'}},
                        'bar': {'color': xg_color},
                        'bgcolor': "rgba(255,255,255,0.05)",
                        'steps': [
                            {'range': [0, 10], 'color': "rgba(255,82,82,0.3)"},
                            {'range': [10, 30], 'color': "rgba(255,215,64,0.3)"},
                            {'range': [30, 100], 'color': "rgba(0,230,118,0.3)"}],
                    }
                ))
                fig_gauge.update_layout(paper_bgcolor="#0B0F19", font={'color': "white"}, height=250,
                                        margin=dict(l=30, r=30, t=60, b=20))
                st.plotly_chart(fig_gauge, use_container_width=True)
            else:
                st.warning("Model file not found. Run `python train_model.py` first.")
        except Exception as e:
            st.error(f"Simulator error: {e}")

# ── Tab 6: Scoring Zones ──
with tab6:
    st.info("ℹ️ **Scoring Zones Heatmap**: Shows how likely a goal is from every position on the pitch. Red/orange zones have the highest chance of scoring, while blue/cool zones are low-probability areas. This assumes a standard open-play right-footed shot with no defensive pressure.")
    st.markdown('<div class="section-header">Scoring Probability by Pitch Zone</div>',
                unsafe_allow_html=True)

    with st.spinner("Generating heatmap..."):
        heatmap = generate_xg_heatmap(model, resolution=1.0)
        
        fig_plotly = go.Figure(data=go.Heatmap(
            z=heatmap["xg_grid"],
            x=heatmap["x_grid"][0],
            y=heatmap["y_grid"][:, 0],
            colorscale="YlOrRd",
            colorbar=dict(title=dict(text="Goal Prob", font=dict(color="white")), tickfont=dict(color="white")),
            opacity=0.8,
            hoverinfo="x+y+z",
            hovertemplate="X: %{x}<br>Y: %{y}<br>Goal Probability: %{z:.1%}<extra></extra>"
        ))
        
        line_color = "rgba(255,255,255,0.2)"
        fig_plotly.update_layout(
            shapes=[
                dict(type="rect", x0=60, y0=0, x1=120, y1=80, line=dict(color=line_color, width=1)),
                dict(type="rect", x0=102, y0=18, x1=120, y1=62, line=dict(color=line_color, width=1)),
                dict(type="rect", x0=114, y0=30, x1=120, y1=50, line=dict(color=line_color, width=1)),
                dict(type="rect", x0=120, y0=36, x1=122, y1=44, line=dict(color=line_color, width=1)),
                dict(type="circle", x0=107.5, y0=39.5, x1=108.5, y1=40.5, fillcolor=line_color, line_color=line_color)
            ],
            title=dict(text="Scoring Probability from Every Position", font=dict(color="white", size=20, family="Inter")),
            xaxis=dict(title="Pitch Length (yards)", color="white", range=[60, 122]),
            yaxis=dict(title="Pitch Width (yards)", color="white", range=[-5, 85]),
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#1A2333",
            height=600,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_plotly, use_container_width=True)
        st.caption("ℹ️ **How to read this chart**: Brighter/redder areas = higher chance of scoring from that spot. The zone right in front of the goal is the highest, while long-range shots and tight angles are very low probability.")

# ── Tab 7: Model Accuracy ──
with tab7:
    st.info("ℹ️ **Model Accuracy**: This tab shows how well our Machine Learning model performs. Lower Log Loss = better predictions. Higher ROC-AUC = better at distinguishing goals from non-goals. A perfect model scores 0.0 Log Loss and 1.0 AUC.")
    st.markdown('<div class="section-header">Model Evaluation</div>',
                unsafe_allow_html=True)

    if "is_goal" in df.columns and "predicted_xg" in df.columns:
        valid = df.dropna(subset=["predicted_xg"])
        y_true = valid["is_goal"].values
        y_pred = valid["predicted_xg"].values

        # Metrics
        from sklearn.metrics import log_loss, roc_auc_score
        m1, m2 = st.columns(2)
        with m1:
            ll = log_loss(y_true, np.clip(y_pred, 1e-7, 1-1e-7))
            st.metric("Log Loss (lower = better)", f"{ll:.4f}")
        with m2:
            auc = roc_auc_score(y_true, y_pred)
            st.metric("ROC-AUC (higher = better)", f"{auc:.4f}")

        st.caption(f"ℹ️ Our model achieves a **Log Loss of {ll:.4f}** and **ROC-AUC of {auc:.4f}**. For reference, a random guess would score ~0.69 Log Loss and 0.50 AUC, so our model is significantly better than random.")

        # Plots
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Calibration Curve</div>', unsafe_allow_html=True)
            fig_cal = plot_calibration(y_true, y_pred)
            st.pyplot(fig_cal, use_container_width=True)
            plt.close(fig_cal)
            st.caption("ℹ️ **Calibration**: Shows if the model's predicted probabilities match reality. If the model says '20% goal chance', do ~20% of those shots actually go in? A perfect model follows the diagonal line.")
        with col2:
            st.markdown('<div class="section-header">ROC Curve</div>', unsafe_allow_html=True)
            fig_roc = plot_roc(y_true, y_pred)
            st.pyplot(fig_roc, use_container_width=True)
            plt.close(fig_roc)
            st.caption("ℹ️ **ROC Curve**: Measures how well the model separates goals from non-goals. A curve that hugs the top-left corner is excellent. The diagonal dotted line represents a random guess.")

        # Feature importance
        if len(feat_imp) > 0:
            st.markdown('<div class="section-header">What the Model Considers Most Important</div>',
                        unsafe_allow_html=True)
            fi = feat_imp.copy()
            fi.index = fi.index.astype(str)
            fi = pd.to_numeric(fi, errors="coerce").dropna().sort_values(ascending=False)
            # Rename technical feature names to readable labels
            label_map = {
                "is_header": "Header",
                "num_defenders_in_cone": "Defenders in Shooting Cone",
                "is_penalty": "Penalty Kick",
                "angle": "Shooting Angle",
                "distance": "Distance to Goal",
                "is_central": "Central Position",
                "is_lob": "Lob Shot",
                "is_left_foot": "Left Foot",
                "gk_distance": "Goalkeeper Distance",
                "is_from_corner": "From Corner Kick",
                "under_pressure": "Under Pressure",
                "is_volley": "Volley",
                "distance_to_near_post": "Distance to Near Post",
                "is_free_kick": "Free Kick",
                "is_preferred_foot": "Preferred Foot",
                "is_right_foot": "Right Foot",
                "is_half_volley": "Half Volley",
                "is_open_play": "Open Play",
                "is_from_counter": "Counter Attack",
            }
            fi.index = [label_map.get(n, n.replace("_", " ").title()) for n in fi.index]
            fig_fi = plot_feature_importance(fi)
            st.pyplot(fig_fi, use_container_width=True)
            plt.close(fig_fi)
            st.caption("ℹ️ **Feature Importance**: Shows which factors matter most when the model predicts if a shot will be a goal. 'Distance' and 'angle' are typically the biggest drivers.")

        # StatsBomb comparison
        if "shot_statsbomb_xg" in valid.columns:
            st.markdown('<div class="section-header">Our Model vs StatsBomb (Industry Standard)</div>',
                        unsafe_allow_html=True)
            comparison = valid[["predicted_xg", "shot_statsbomb_xg"]].dropna()
            if len(comparison) > 0:
                fig_compare = px.scatter(
                    comparison, x="shot_statsbomb_xg", y="predicted_xg",
                    opacity=0.3,
                    labels={"shot_statsbomb_xg": "StatsBomb Goal Prob", "predicted_xg": "Our Goal Prob"},
                    title="Our Model vs StatsBomb (Industry Standard)",
                    template="plotly_dark",
                )
                fig_compare.add_shape(
                    type="line", x0=0, y0=0, x1=1, y1=1,
                    line=dict(dash="dash", color="#8B949E")
                )
                fig_compare.update_layout(
                    paper_bgcolor="#0B0F19", plot_bgcolor="#1A2333",
                    font=dict(family="Inter")
                )
                st.plotly_chart(fig_compare, use_container_width=True)
                corr = comparison["predicted_xg"].corr(comparison["shot_statsbomb_xg"])
                st.caption(f"ℹ️ **Correlation: {corr:.4f}** — A correlation close to 1.0 means our model closely agrees with StatsBomb's industry-leading model. Points near the dashed diagonal line = strong agreement.")
    else:
        st.info("Run the training pipeline first to see model evaluation.")

# ── Tab 8: Fun & Games ──
with tab8:
    st.info("ℹ️ **Fun & Games**: Test your football instincts, collect player cards, and compete against the AI!")
    
    fun_sub = st.radio("Choose a Game:", [
        "🏆 Miracle Goals", "⚽ Goal or No Goal?", "🃏 Player Trading Cards", "🎲 Beat the Model"
    ], horizontal=True, key="fun_sub")
    
    # ─── 1. Miracle Goals ───
    if fun_sub == "🏆 Miracle Goals":
        st.markdown('<div class="section-header">🏆 "Against All Odds" — Top 10 Miracle Goals</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#8B949E;font-size:0.85rem;">These goals had the lowest probability of going in. Pure magic!</p>', unsafe_allow_html=True)
        
        if "is_goal" in df.columns and "predicted_xg" in df.columns:
            miracle_goals = df[df["is_goal"] == 1].sort_values("predicted_xg").head(10)
            for i, (_, row) in enumerate(miracle_goals.iterrows(), 1):
                player = row.get("player", "Unknown")
                team = row.get("team", "Unknown")
                xg = row.get("predicted_xg", 0.0)
                dist = row.get("distance", 0)
                minute = int(row.get("minute", 0))
                match = match_mapping.get(row.get("match_id"), str(row.get("match_id")))
                medal = "🥇" if i == 1 else ("🥈" if i == 2 else ("🥉" if i == 3 else f"#{i}"))
                
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #1A2333 0%, #0B0F19 100%); padding: 18px; border-radius: 12px; margin-bottom: 12px; border-left: 5px solid {'#FFD700' if i <= 3 else '#00FFCC'}; box-shadow: 0 2px 8px rgba(0,0,0,0.3);">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <span style="font-size:1.5rem;">{medal}</span>
                            <span style="color:white; font-family:'Oswald'; font-size:1.2rem; margin-left:8px;">{player}</span>
                            <span style="color:#8B949E; font-size:0.9rem; margin-left:6px;">{get_flag(team)} {team}</span>
                        </div>
                        <div style="text-align:right;">
                            <span style="background:#FF0055; color:white; padding:4px 12px; border-radius:20px; font-family:'Oswald'; font-size:1.1rem;">{xg:.1%} chance</span>
                        </div>
                    </div>
                    <p style="margin:8px 0 0 38px; color:#8B949E; font-size:0.85rem;">
                        ⏱️ {minute}' | 📏 {dist:.1f} yards | 🏟️ {match}
                    </p>
                </div>
                """, unsafe_allow_html=True)

    # ─── 2. Goal or No Goal? ───
    elif fun_sub == "⚽ Goal or No Goal?":
        st.markdown('<div class="section-header">⚽ Goal or No Goal?</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#8B949E;font-size:0.85rem;">A shot appears on the pitch. You decide: did it go in? Build your streak!</p>', unsafe_allow_html=True)

        # Session state
        if "gng_shot" not in st.session_state:
            st.session_state.gng_shot = None
            st.session_state.gng_streak = 0
            st.session_state.gng_best = 0
            st.session_state.gng_total = 0
            st.session_state.gng_correct = 0
            st.session_state.gng_revealed = False

        # Scoreboard
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown(f"""<div class="metric-card"><div class="metric-value">🔥 {st.session_state.gng_streak}</div><div class="metric-label">Current Streak</div></div>""", unsafe_allow_html=True)
        with sc2:
            st.markdown(f"""<div class="metric-card"><div class="metric-value">⭐ {st.session_state.gng_best}</div><div class="metric-label">Best Streak</div></div>""", unsafe_allow_html=True)
        with sc3:
            acc = (st.session_state.gng_correct / st.session_state.gng_total * 100) if st.session_state.gng_total > 0 else 0
            st.markdown(f"""<div class="metric-card"><div class="metric-value">🎯 {acc:.0f}%</div><div class="metric-label">Accuracy ({st.session_state.gng_correct}/{st.session_state.gng_total})</div></div>""", unsafe_allow_html=True)

        st.markdown("")

        if st.button("🎰 New Shot!", key="gng_new", use_container_width=True):
            st.session_state.gng_shot = df.sample(1).iloc[0]
            st.session_state.gng_revealed = False

        if st.session_state.gng_shot is not None:
            shot = st.session_state.gng_shot
            is_goal = int(shot.get("is_goal", 0)) == 1

            gc1, gc2 = st.columns([1, 1])
            with gc1:
                st.markdown("#### 📋 Shot Info")
                st.write(f"**Player:** {shot.get('player', '???')}")
                st.write(f"**Team:** {get_flag(shot.get('team', ''))} {shot.get('team', '???')}")
                st.write(f"**Minute:** {int(shot.get('minute', 0))}'")
                st.write(f"**Distance:** {shot.get('distance', 0):.1f} yards")
                header = "✅ Yes" if shot.get("is_header") == 1 else "❌ No"
                pressure = "✅ Yes" if shot.get("under_pressure") == 1 else "❌ No"
                st.write(f"**Header:** {header}")
                st.write(f"**Under Pressure:** {pressure}")

            with gc2:
                fig_gng = go.Figure()
                fig_gng.add_trace(go.Scatter(
                    x=[shot["x"], 120], y=[shot["y"], 40], mode="lines",
                    line=dict(color="rgba(255,255,255,0.3)", width=2, dash="dash"),
                    showlegend=False, hoverinfo="skip"
                ))
                fig_gng.add_trace(go.Scatter(
                    x=[shot["x"]], y=[shot["y"]], mode="markers",
                    marker=dict(size=18, color="#FFD700", symbol="circle",
                                line=dict(width=2, color="white")),
                    showlegend=False, hoverinfo="skip"
                ))
                fig_gng = draw_plotly_pitch(fig_gng, half=True)
                fig_gng.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig_gng, use_container_width=True)
    # ─── 3. Player Trading Cards ───
    elif fun_sub == "🃏 Player Trading Cards":
        def compute_card_stats(player_name, match_label=None):
            """Compute card stats based on role and available data."""
            # Fallback to shot-only data if player_stats_df is empty
            if player_stats_df is None or player_stats_df.empty:
                if match_label and card_match_sel:
                    pdf = df[(df["player"] == player_name) & (df["match_id"] == card_match_sel)]
                else:
                    pdf = df[df["player"] == player_name]
                shots = len(pdf)
                goals = int(pdf["is_goal"].sum()) if "is_goal" in pdf.columns else 0
                avg_xg = pdf["predicted_xg"].mean() if "predicted_xg" in pdf.columns and shots > 0 else 0
                total_xg = pdf["predicted_xg"].sum() if "predicted_xg" in pdf.columns else 0
                avg_dist = pdf["distance"].mean() if "distance" in pdf.columns and shots > 0 else 0
                conversion = (goals / shots * 100) if shots > 0 else 0
                clinical = (goals - total_xg) if shots > 0 else 0
                headers = int(pdf["is_header"].sum()) if "is_header" in pdf.columns else 0
                penalties = int(pdf["is_penalty"].sum()) if "is_penalty" in pdf.columns else 0
                under_press = int(pdf["under_pressure"].sum()) if "under_pressure" in pdf.columns else 0
                on_target = 0
                if "shot_outcome" in pdf.columns:
                    on_target = int(pdf["shot_outcome"].fillna("").str.contains("Goal|Saved", case=False).sum())
                accuracy = (on_target / shots * 100) if shots > 0 else 0
                
                position = "FWD"
                if avg_dist > 25: position = "MID"
                elif headers > shots * 0.4: position = "CF"
                    
                rating = min(99, max(40, int(30 + (goals * 3) + (conversion * 0.4) + (clinical * 8) + min(shots * 0.3, 15))))
                
                return {
                    "position": position, "rating": rating,
                    "stat1": ("Goals", goals), "stat2": ("Shots", shots), "stat3": ("On Target", f"{accuracy:.0f}%"),
                    "stat4": ("Conv Rate", f"{conversion:.0f}%"), "stat5": ("Clinical", f"{clinical:+.1f}"), "stat6": ("Total xG", f"{total_xg:.1f}"),
                    "stat7": ("Avg Dist", f"{avg_dist:.0f}yd"), "stat8": ("Headers", headers), "stat9": ("Pressured", under_press)
                }

            # New comprehensive stats logic
            if match_label and card_match_sel:
                ps_df = player_stats_df[(player_stats_df["player"] == player_name) & (player_stats_df["match_id"] == card_match_sel)]
            else:
                ps_df = player_stats_df[player_stats_df["player"] == player_name]
                
            if ps_df.empty:
                return {
                    "position": "NA", "rating": 40, 
                    "goals": 0, "shots": 0, "accuracy": 0, "conversion": 0, "total_xg": 0, "avg_dist": 0, "clinical": 0, "headers": 0, "under_press": 0,
                    "stat1":("-",0), "stat2":("-",0), "stat3":("-",0), "stat4":("-",0), "stat5":("-",0), "stat6":("-",0), "stat7":("-",0), "stat8":("-",0), "stat9":("-",0)
                }
                
            matches = len(ps_df) if not match_label else 1
            passes = ps_df["passes"].sum()
            completed_passes = ps_df["completed_passes"].sum()
            pass_acc = (completed_passes / passes * 100) if passes > 0 else 0
            key_passes = ps_df["key_passes"].sum()
            tackles = ps_df["tackles"].sum()
            interceptions = ps_df["interceptions"].sum()
            clearances = ps_df["clearances"].sum()
            blocks = ps_df["blocks"].sum()
            recoveries = ps_df["recoveries"].sum()
            saves = ps_df["saves"].sum()
            goals_conceded = ps_df["goals_conceded"].sum()
            shots = ps_df["shots"].sum()
            goals = ps_df["goals"].sum()
            sot = ps_df["shots_on_target"].sum()
            xg = ps_df["xg"].sum()
            
            if saves > 0 or (passes < 20*matches and tackles < 2*matches and shots == 0):
                position = "GK"
            elif tackles + interceptions + clearances > (shots + key_passes) * 2:
                position = "DEF"
            elif passes > (shots * 5) and key_passes >= shots:
                position = "MID"
            else:
                position = "FWD"
                
            p_m = lambda x: x / matches if matches > 0 else 0
            rating = 50.0
            
            if position == "GK":
                rating += (p_m(saves) * 6) - (p_m(goals_conceded) * 4) + (pass_acc * 0.1)
                stat_grid = [
                    ("Saves", saves), ("Goals Conc", goals_conceded), ("Pass Acc", f"{pass_acc:.0f}%"),
                    ("Passes", passes), ("Recoveries", recoveries), ("Clearances", clearances),
                    ("-", "-"), ("-", "-"), ("-", "-")
                ]
            elif position == "DEF":
                rating += (p_m(tackles) * 4) + (p_m(interceptions) * 4) + (p_m(clearances) * 2) + (p_m(blocks) * 3) + (pass_acc * 0.15)
                stat_grid = [
                    ("Tackles", tackles), ("Intercept", interceptions), ("Clearances", clearances),
                    ("Blocks", blocks), ("Recoveries", recoveries), ("Pass Acc", f"{pass_acc:.0f}%"),
                    ("Key Passes", key_passes), ("Goals", goals), ("xG", f"{xg:.1f}")
                ]
            elif position == "MID":
                rating += (p_m(key_passes) * 6) + (pass_acc * 0.2) + (p_m(passes) * 0.2) + (p_m(tackles) * 2) + (p_m(goals) * 5)
                stat_grid = [
                    ("Pass Acc", f"{pass_acc:.0f}%"), ("Key Passes", key_passes), ("Passes", passes),
                    ("Goals", goals), ("xG", f"{xg:.1f}"), ("Shots", shots),
                    ("Tackles", tackles), ("Recoveries", recoveries), ("Intercept", interceptions)
                ]
            else: # FWD
                rating += (p_m(goals) * 8) + (p_m(xg) * 4) + (p_m(sot) * 3) + (p_m(key_passes) * 3) + (p_m(shots) * 1)
                stat_grid = [
                    ("Goals", goals), ("xG", f"{xg:.1f}"), ("Shots", shots),
                    ("On Target", sot), ("Conv Rate", f"{(goals/shots*100):.0f}%" if shots else "0%"), ("Key Passes", key_passes),
                    ("Pass Acc", f"{pass_acc:.0f}%"), ("Tackles", tackles), ("Recoveries", recoveries)
                ]
                
            rating = min(99, max(40, int(rating)))
            
            stats_dict = {
                "position": position, "rating": rating,
                "goals": goals, "shots": shots, "accuracy": (sot/shots*100) if shots else 0,
                "conversion": (goals/shots*100) if shots else 0, "total_xg": xg, "avg_dist": 0,
                "clinical": goals - xg, "headers": 0, "under_press": 0
            }
            for i, (label, val) in enumerate(stat_grid):
                stats_dict[f"stat{i+1}"] = (label, val)
                
            return stats_dict

        def render_card(player_name, team, stats, match_label=None):
            """Render a premium FIFA-style trading card in HTML."""
            rating = stats["rating"]
            pos = stats["position"]
            
            if rating >= 85: 
                tier, tier_color = "WORLD CLASS", "#FFD700"
                tier_bg = "linear-gradient(135deg, #1a1a2e 0%, #16213e 30%, #0f3460 60%, #1a1a2e 100%)"
            elif rating >= 75: 
                tier, tier_color = "ELITE", "#00FFCC"
                tier_bg = "linear-gradient(135deg, #0B0F19 0%, #1A2333 50%, #0B0F19 100%)"
            elif rating >= 65: 
                tier, tier_color = "RARE", "#0066FF"
                tier_bg = "linear-gradient(135deg, #0B0F19 0%, #1A2333 100%)"
            else: 
                tier, tier_color = "COMMON", "#8B949E"
                tier_bg = "linear-gradient(135deg, #1A2333 0%, #0B0F19 100%)"

            match_badge = ""
            if match_label:
                match_badge = f'<div style="background:{tier_color}22; color:{tier_color}; font-size:0.65rem; padding:3px 8px; border-radius:12px; margin-top:4px; display:inline-block;">📅 {match_label}</div>'

            html = f"""
<div style="background:{tier_bg}; border:2px solid {tier_color}; border-radius:20px; padding:20px; text-align:center; max-width:300px; margin:0 auto; box-shadow: 0 12px 40px rgba(0,0,0,0.6); position:relative; overflow:hidden;">
    <div style="position:absolute; top:0; left:0; right:0; height:3px; background:linear-gradient(90deg, transparent, {tier_color}, transparent);"></div>
    <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">
        <div style="text-align:left;">
            <div style="font-family:'Oswald'; font-size:2.8rem; color:{tier_color}; font-weight:700; line-height:1;">{rating}</div>
            <div style="font-family:'Oswald'; font-size:1rem; color:{tier_color}; font-weight:600;">{pos}</div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:1.8rem;">{get_flag(team)}</div>
        </div>
    </div>
    <div style="font-family:'Oswald'; font-size:1.5rem; color:white; text-transform:uppercase; letter-spacing:2px; margin-top:16px;">{player_name}</div>
    <div style="color:#8B949E; font-size:0.8rem;">{get_flag(team)} {team}</div>
    <div style="font-family:'Oswald'; font-size:0.65rem; color:{tier_color}; letter-spacing:4px; margin:4px 0;">{tier}</div>
    {match_badge}
    <hr style="border-color:{tier_color}33; margin:12px 0;">
    <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px; text-align:center;">
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat1'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat1'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat2'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat2'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat3'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat3'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat4'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat4'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat5'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat5'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat6'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat6'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat7'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat7'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat8'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat8'][0]}</div></div>
        <div><div style="color:{tier_color}; font-family:'Oswald'; font-size:1.4rem;">{stats['stat9'][1]}</div><div style="color:#8B949E; font-size:0.6rem; text-transform:uppercase; letter-spacing:1px;">{stats['stat9'][0]}</div></div>
    </div>
</div>
"""
            return html.replace("\n", "")

        # Mode selector: Overall or Match-Specific
        card_mode = st.radio("📊 Stats Mode:", ["Overall (All Matches)", "Match Specific"], horizontal=True, key="card_mode")
        
        card_match_label = None
        card_match_sel = None
        card_data = df  # default to all data
        if card_mode == "Match Specific":
            cmc1, cmc2 = st.columns(2)
            with cmc1:
                card_comps = ["All Competitions"] + sorted(df["competition"].dropna().unique().tolist())
                card_comp = st.selectbox("🏆 Competition", card_comps, key="card_comp_sel")
            card_pool = df if card_comp == "All Competitions" else df[df["competition"] == card_comp]
            with cmc2:
                card_match_ids = list(card_pool["match_id"].unique())
                card_match_sel = st.selectbox("🏟️ Match", card_match_ids, 
                                              format_func=lambda x: match_mapping.get(x, str(x)), 
                                              key="card_match_sel")
            card_data = card_pool[card_pool["match_id"] == card_match_sel]
            card_match_label = match_mapping.get(card_match_sel, str(card_match_sel))

        all_card_players = sorted(card_data["player"].dropna().unique().tolist())
        if len(all_card_players) == 0:
            st.warning("No players found for the selected match/competition.")
        else:
            cc1, cc2 = st.columns(2)
            with cc1:
                card_p1 = st.selectbox("🃏 Player 1", all_card_players, key="card_p1")
            with cc2:
                all_dataset_players = sorted(df["player"].dropna().unique().tolist())
                card_p2 = st.selectbox("🃏 Player 2 (Compare)", ["None"] + all_dataset_players, key="card_p2")

            rc1, rc2 = st.columns(2)
            with rc1:
                p1_df = card_data[card_data["player"] == card_p1]
                p1_team = p1_df["team"].mode().iloc[0] if len(p1_df) > 0 else "Unknown"
                p1_stats = compute_card_stats(card_p1, card_match_label if card_mode == "Match Specific" else None)
                st.markdown(render_card(card_p1, p1_team, p1_stats, card_match_label if card_mode == "Match Specific" else None), unsafe_allow_html=True)
            with rc2:
                if card_p2 != "None":
                    p2_df = df[df["player"] == card_p2]
                    p2_team = p2_df["team"].mode().iloc[0] if len(p2_df) > 0 else "Unknown"
                    p2_stats = compute_card_stats(card_p2, None) # Always overall for P2 to make cross-comparisons easy
                    st.markdown(render_card(card_p2, p2_team, p2_stats, None), unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style="border:2px dashed #8B949E33; border-radius:20px; padding:100px 24px; text-align:center; max-width:300px; margin:0 auto;">
                        <div style="font-size:2.5rem; margin-bottom:12px;">🆚</div>
                        <div style="color:#8B949E; font-family:'Oswald'; font-size:1rem; letter-spacing:2px;">SELECT A PLAYER<br>TO COMPARE</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Comparison breakdown
            if card_p2 != "None":
                st.markdown('<div class="section-header" style="margin-top:30px;">📊 Head-to-Head Breakdown</div>', unsafe_allow_html=True)
                compare_metrics = ["rating", "goals", "shots", "accuracy", "conversion", "total_xg", "avg_dist", "clinical", "headers", "under_press"]
                compare_labels = ["⭐ Overall Rating", "⚽ Goals", "🎯 Shots", "🥅 On Target %", "📈 Conversion %", "📊 Total xG", "📏 Avg Distance", "🔬 Clinical +/-", "🗣️ Headers", "💪 Under Pressure"]
                
                for metric, label in zip(compare_metrics, compare_labels):
                    v1 = p1_stats[metric]
                    v2 = p2_stats[metric]
                    winner = "tie"
                    if metric in ["avg_dist"]:
                        winner = "p1" if v1 < v2 else ("p2" if v2 < v1 else "tie")
                    else:
                        winner = "p1" if v1 > v2 else ("p2" if v2 > v1 else "tie")
                    c1_color = "#00FFCC" if winner == "p1" else ("#FF0055" if winner == "p2" else "#8B949E")
                    c2_color = "#00FFCC" if winner == "p2" else ("#FF0055" if winner == "p1" else "#8B949E")
                    
                    # Format display value
                    fmt = f"{v1:.1f}" if isinstance(v1, float) else str(v1)
                    fmt2 = f"{v2:.1f}" if isinstance(v2, float) else str(v2)
                    
                    st.markdown(f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:10px 20px; margin:4px 0; background:#1A2333; border-radius:10px; border-left:3px solid {c1_color}; border-right:3px solid {c2_color};">
                        <span style="color:{c1_color}; font-family:'Oswald'; font-size:1.2rem; width:80px; text-align:left;">{fmt}</span>
                        <span style="color:#E6EDF3; font-size:0.85rem; flex:1; text-align:center;">{label}</span>
                        <span style="color:{c2_color}; font-family:'Oswald'; font-size:1.2rem; width:80px; text-align:right;">{fmt2}</span>
                    </div>
                    """, unsafe_allow_html=True)

    # ─── 4. Beat the Model ───
    elif fun_sub == "🎲 Beat the Model":
        st.markdown('<div class="section-header">🎲 "Beat the Model" Quiz</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#8B949E;font-size:0.85rem;">Can you guess the Goal Probability better than the AI?</p>', unsafe_allow_html=True)
    
        if "quiz_shot" not in st.session_state:
            st.session_state.quiz_shot = None
            
        if st.button("🔄 Generate Random Shot"):
            st.session_state.quiz_shot = df.sample(1).iloc[0]
            st.session_state.quiz_guess = None
            st.session_state.show_answer = False
            
        if st.session_state.quiz_shot is not None:
            shot = st.session_state.quiz_shot
            
            qc1, qc2 = st.columns([1, 1])
            with qc1:
                st.markdown("#### Shot Details:")
                st.write(f"**Player:** {shot.get('player', 'Unknown')}")
                st.write(f"**Distance:** {shot.get('distance', 0):.1f} yards")
                st.write(f"**Header:** {'Yes' if shot.get('is_header') == 1 else 'No'}")
                st.write(f"**Pressure:** {'Yes' if shot.get('under_pressure') == 1 else 'No'}")
                st.write(f"**Outcome:** {shot.get('shot_outcome', 'Unknown')}")
                
                guess = st.slider("Your Guess (Probability %):", 0, 100, 50, key="quiz_guess_slider")
                if st.button("Check Answer!"):
                    st.session_state.show_answer = True
                    
            with qc2:
                fig_quiz = go.Figure()
                fig_quiz.add_trace(go.Scatter(
                    x=[shot['x'], 120], y=[shot['y'], 40], mode="lines",
                    line=dict(color="rgba(255,215,64,0.5)", width=2, dash="dash"),
                    showlegend=False, hoverinfo="skip"
                ))
                fig_quiz.add_trace(go.Scatter(
                    x=[shot['x']], y=[shot['y']], mode="markers",
                    marker=dict(size=15, color="#448AFF", line=dict(width=2, color="white")),
                    showlegend=False
                ))
                fig_quiz = draw_plotly_pitch(fig_quiz, half=True)
                fig_quiz.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig_quiz, use_container_width=True)
                
            if st.session_state.get("show_answer", False):
                actual_prob = shot.get("predicted_xg", 0.0) * 100
                diff = abs(guess - actual_prob)
                
                st.markdown(f"### AI Model Prediction: **{actual_prob:.1f}%**")
                
                if diff < 5:
                    st.success(f"🎯 Incredible! You were only off by {diff:.1f}%. You are a tactical genius!")
                elif diff < 15:
                    st.info(f"👍 Not bad! You were off by {diff:.1f}%.")
                else:
                    st.warning(f"😬 Way off! You missed by {diff:.1f}%. The model knows best.")

