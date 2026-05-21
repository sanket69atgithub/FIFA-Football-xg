"""
config.py — Central configuration for the FIFA World Cup 2026 xG Model Pipeline.

Contains pitch dimensions, goal geometry, competition mappings, team lists,
and styling constants used across all modules.
"""

import os

# ──────────────────────────────────────────────────────────────────────────────
# Pitch Dimensions (StatsBomb coordinate system)
# StatsBomb uses a 120 x 80 yard pitch:
#   - x ∈ [0, 120], left-to-right (attacking direction)
#   - y ∈ [0, 80],  bottom-to-top
# ──────────────────────────────────────────────────────────────────────────────
PITCH_LENGTH = 120  # yards
PITCH_WIDTH = 80    # yards

# Goal geometry: The goal is centered on x=120, spanning y=36 to y=44
GOAL_CENTER_X = 120.0
GOAL_CENTER_Y = 40.0
GOAL_WIDTH = 8.0  # yards (standard goal = 8 yards / 7.32 meters)
GOAL_POST_LEFT_Y = 36.0   # (120, 36)
GOAL_POST_RIGHT_Y = 44.0  # (120, 44)

# Penalty spot
PENALTY_SPOT_X = 108.0
PENALTY_SPOT_Y = 40.0

# Attacking third starts at x = 80
ATTACKING_THIRD_X = 80.0

# ──────────────────────────────────────────────────────────────────────────────
# StatsBomb Competition & Season IDs
# Used by statsbombpy: sb.matches(competition_id=X, season_id=Y)
# ──────────────────────────────────────────────────────────────────────────────
STATSBOMB_COMPETITIONS = {
    # International tournaments (primary training data)
    "FIFA World Cup 2022": {"competition_id": 43, "season_id": 106},
    "FIFA World Cup 2018": {"competition_id": 43, "season_id": 3},
    "Euro 2024": {"competition_id": 55, "season_id": 282},
    "Euro 2020": {"competition_id": 55, "season_id": 43},
    "Copa America 2024": {"competition_id": 223, "season_id": 282},

    # Club leagues (supplementary — larger sample size)
    "La Liga 2020/21": {"competition_id": 11, "season_id": 90},
    "La Liga 2019/20": {"competition_id": 11, "season_id": 42},
    "Ligue 1 2022/23": {"competition_id": 7, "season_id": 235},
    "Bundesliga 2023/24": {"competition_id": 9, "season_id": 281},
}

# ──────────────────────────────────────────────────────────────────────────────
# FIFA World Cup 2026 — Expected/Qualified Teams
# (As of May 2026; update as official qualifications are confirmed)
# ──────────────────────────────────────────────────────────────────────────────
WC_2026_TEAMS = [
    # Host nations (auto-qualified)
    "United States", "Mexico", "Canada",
    # Europe (UEFA)
    "France", "England", "Spain", "Germany", "Portugal", "Netherlands",
    "Belgium", "Croatia", "Italy", "Denmark", "Switzerland", "Austria",
    "Serbia", "Scotland",
    # South America (CONMEBOL)
    "Argentina", "Brazil", "Uruguay", "Colombia", "Ecuador", "Paraguay",
    # Africa (CAF)
    "Morocco", "Senegal", "Nigeria", "Cameroon", "Egypt",
    # Asia (AFC)
    "Japan", "South Korea", "Australia", "Saudi Arabia", "Iran",
    # CONCACAF
    "Costa Rica", "Jamaica", "Honduras",
    # Oceania
    "New Zealand",
]

# ──────────────────────────────────────────────────────────────────────────────
# Model Configuration
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "data", "xg_model.joblib")
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), "data")

# ──────────────────────────────────────────────────────────────────────────────
# Styling Constants for Dashboard & Plots
# ──────────────────────────────────────────────────────────────────────────────
COLORS = {
    "goal": "#00FFCC",         # Neon Cyan for goals (pops on green pitch)
    "no_goal": "#FF0055",      # Neon Pink for misses
    "primary": "#00FFCC",      # Cyan accent
    "secondary": "#0066FF",    # Deep Blue accent
    "dark_bg": "#0B0F19",      # Midnight Blue background
    "card_bg": "#1A2333",      # Lighter slate blue for cards
    "text": "#E6EDF3",         # Light text
    "text_muted": "#8B949E",   # Muted text
    "gradient_start": "#00FFCC",
    "gradient_end": "#0066FF",
    "heatmap_cmap": "magma",   # Switched to magma to look better on green
}

POSITION_GROUPS = {
    "Striker": ["FW", "CF", "ST", "LW", "RW"],
    "Midfielder": ["MF", "CM", "CAM", "CDM", "LM", "RM", "AM"],
    "Defender": ["DF", "CB", "LB", "RB", "LWB", "RWB"],
    "Goalkeeper": ["GK"],
}
