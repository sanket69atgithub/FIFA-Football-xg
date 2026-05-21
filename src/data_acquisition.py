"""
data_acquisition.py — Data fetching from StatsBomb Open Data.

StatsBomb provides free, coordinate-level shot event data with freeze frames.
Data Attribution: All event-level data courtesy of StatsBomb (statsbomb.com).
"""

import os, sys
import pandas as pd
import numpy as np
from statsbombpy import sb
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STATSBOMB_COMPETITIONS, DATA_CACHE_DIR

warnings.filterwarnings("ignore", category=FutureWarning)


def fetch_matches_for_competition(competition_id, season_id):
    """Fetch all match metadata for a competition + season."""
    try:
        return sb.matches(competition_id=competition_id, season_id=season_id)
    except Exception as e:
        print(f"  Warning: comp={competition_id}, season={season_id}: {e}")
        return pd.DataFrame()


def process_match_events(match_id):
    """Extract shot events and aggregate player match stats from a single match."""
    try:
        events = sb.events(match_id=match_id)
    except Exception as e:
        print(f"    Failed match {match_id}: {e}")
        return pd.DataFrame(), pd.DataFrame()

    if events.empty or "type" not in events.columns:
        return pd.DataFrame(), pd.DataFrame()

    # --- 1. SHOTS EXTRACTION ---
    shots = events[events["type"] == "Shot"].copy()
    if not shots.empty:
        shots["x"] = shots["location"].apply(
            lambda loc: loc[0] if isinstance(loc, (list, np.ndarray)) and len(loc) >= 2 else np.nan
        )
        shots["y"] = shots["location"].apply(
            lambda loc: loc[1] if isinstance(loc, (list, np.ndarray)) and len(loc) >= 2 else np.nan
        )

        if "shot_end_location" in shots.columns:
            shots["end_x"] = shots["shot_end_location"].apply(
                lambda loc: loc[0] if isinstance(loc, (list, np.ndarray)) and len(loc) >= 1 else np.nan
            )
            shots["end_y"] = shots["shot_end_location"].apply(
                lambda loc: loc[1] if isinstance(loc, (list, np.ndarray)) and len(loc) >= 2 else np.nan
            )
            shots["end_z"] = shots["shot_end_location"].apply(
                lambda loc: loc[2] if isinstance(loc, (list, np.ndarray)) and len(loc) >= 3 else 0.0
            )
        else:
            shots["end_x"], shots["end_y"], shots["end_z"] = np.nan, np.nan, 0.0

        if "pass_assisted_shot_id" in events.columns:
            passes = events[events["type"] == "Pass"].dropna(subset=["pass_assisted_shot_id"])
            if not passes.empty:
                assist_map = dict(zip(passes["pass_assisted_shot_id"], passes["player"]))
                shots["assisting_player"] = shots["id"].map(assist_map)
                
                pass_x_map = dict(zip(passes["pass_assisted_shot_id"], passes["location"].apply(lambda loc: loc[0] if isinstance(loc, (list, np.ndarray)) else np.nan)))
                pass_y_map = dict(zip(passes["pass_assisted_shot_id"], passes["location"].apply(lambda loc: loc[1] if isinstance(loc, (list, np.ndarray)) else np.nan)))
                pass_end_x_map = dict(zip(passes["pass_assisted_shot_id"], passes["pass_end_location"].apply(lambda loc: loc[0] if isinstance(loc, (list, np.ndarray)) else np.nan)))
                pass_end_y_map = dict(zip(passes["pass_assisted_shot_id"], passes["pass_end_location"].apply(lambda loc: loc[1] if isinstance(loc, (list, np.ndarray)) else np.nan)))
                
                shots["assist_x"] = shots["id"].map(pass_x_map)
                shots["assist_y"] = shots["id"].map(pass_y_map)
                shots["assist_end_x"] = shots["id"].map(pass_end_x_map)
                shots["assist_end_y"] = shots["id"].map(pass_end_y_map)
            else:
                shots["assisting_player"] = None
                shots["assist_x"], shots["assist_y"], shots["assist_end_x"], shots["assist_end_y"] = np.nan, np.nan, np.nan, np.nan
        else:
            shots["assisting_player"] = None
            shots["assist_x"], shots["assist_y"], shots["assist_end_x"], shots["assist_end_y"] = np.nan, np.nan, np.nan, np.nan

        cols = ["match_id", "id", "team", "player", "minute", "second", "x", "y",
                "end_x", "end_y", "end_z", "assisting_player",
                "assist_x", "assist_y", "assist_end_x", "assist_end_y",
                "shot_statsbomb_xg", "shot_body_part", "shot_technique",
                "shot_type", "play_pattern", "shot_outcome",
                "shot_freeze_frame", "under_pressure"]
        
        available = [c for c in cols if c in shots.columns]
        shots = shots[available].copy()
        shots["match_id"] = match_id

    # --- 2. PLAYER STATS AGGREGATION ---
    player_events = events.dropna(subset=["player"]).copy()
    stats_list = []
    if not player_events.empty:
        players = player_events["player"].unique()
        for p in players:
            pe = player_events[player_events["player"] == p]
            team = pe["team"].iloc[0] if "team" in pe.columns else "Unknown"
            
            p_passes = pe[pe["type"] == "Pass"]
            total_passes = len(p_passes)
            completed_passes = len(p_passes[p_passes["pass_outcome"].isna()]) if "pass_outcome" in p_passes.columns else total_passes
            key_passes = p_passes["pass_shot_assist"].fillna(False).sum() if "pass_shot_assist" in p_passes.columns else 0
            crosses = p_passes["pass_cross"].fillna(False).sum() if "pass_cross" in p_passes.columns else 0
            
            tackles = len(pe[(pe["type"] == "Duel") & (pe["duel_type"] == "Tackle")]) if "duel_type" in pe.columns else 0
            interceptions = len(pe[pe["type"] == "Interception"])
            clearances = len(pe[pe["type"] == "Clearance"])
            blocks = len(pe[pe["type"] == "Block"])
            recoveries = len(pe[pe["type"] == "Ball Recovery"])
            
            saves, goals_conceded = 0, 0
            if "goalkeeper_type" in pe.columns:
                gk = pe[pe["type"] == "Goal Keeper"]
                saves = len(gk[gk["goalkeeper_type"].isin(["Shot Saved", "Penalty Saved"])])
                goals_conceded = len(gk[gk["goalkeeper_type"].isin(["Goal Conceded", "Penalty Conceded"])])
                
            p_shots = pe[pe["type"] == "Shot"]
            total_shots = len(p_shots)
            goals = len(p_shots[p_shots["shot_outcome"] == "Goal"]) if "shot_outcome" in p_shots.columns else 0
            shots_on_target = len(p_shots[p_shots["shot_outcome"].isin(["Goal", "Saved", "Saved to Post"])]) if "shot_outcome" in p_shots.columns else 0
            xg = p_shots["shot_statsbomb_xg"].sum() if "shot_statsbomb_xg" in p_shots.columns else 0.0
            
            stats_list.append({
                "match_id": match_id,
                "player": p,
                "team": team,
                "passes": total_passes,
                "completed_passes": completed_passes,
                "key_passes": key_passes,
                "crosses": crosses,
                "tackles": tackles,
                "interceptions": interceptions,
                "clearances": clearances,
                "blocks": blocks,
                "recoveries": recoveries,
                "saves": saves,
                "goals_conceded": goals_conceded,
                "shots": total_shots,
                "goals": goals,
                "shots_on_target": shots_on_target,
                "xg": float(xg)
            })
            
    player_stats_df = pd.DataFrame(stats_list)
    return shots, player_stats_df


def fetch_all_data(competitions=None, use_cache=True):
    """Fetch every shot and player stats across all configured competitions. Caches to parquet."""
    if competitions is None:
        competitions = STATSBOMB_COMPETITIONS

    shots_cache = os.path.join(DATA_CACHE_DIR, "all_shots.parquet")
    stats_cache = os.path.join(DATA_CACHE_DIR, "player_match_stats.parquet")
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)

    if use_cache and os.path.exists(shots_cache) and os.path.exists(stats_cache):
        print("Loading cached data...")
        return pd.read_parquet(shots_cache), pd.read_parquet(stats_cache)

    all_shots = []
    all_stats = []
    total_matches = 0

    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    for comp_name, ids in competitions.items():
        print(f"\nFetching: {comp_name}")
        matches = fetch_matches_for_competition(ids["competition_id"], ids["season_id"])
        if matches.empty:
            continue
        print(f"  Found {len(matches)} matches")

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(process_match_events, row["match_id"]): idx for idx, row in matches.iterrows()}
            for idx, future in enumerate(as_completed(futures)):
                shots, stats = future.result()
                if not shots.empty:
                    shots["competition"] = comp_name
                    all_shots.append(shots)
                if not stats.empty:
                    stats["competition"] = comp_name
                    all_stats.append(stats)
                    
                total_matches += 1
                if (idx + 1) % 20 == 0:
                    print(f"    {idx+1}/{len(matches)} matches...")

    shots_df = pd.concat(all_shots, ignore_index=True) if all_shots else pd.DataFrame()
    stats_df = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame()
    
    print(f"\nTotal: {len(shots_df)} shots from {total_matches} matches")
    print(f"Total: {len(stats_df)} player match stats from {total_matches} matches")

    if use_cache:
        shots_df.to_parquet(shots_cache, index=False)
        stats_df.to_parquet(stats_cache, index=False)
        print(f"Cached to {shots_cache} and {stats_cache}")
        
    return shots_df, stats_df


if __name__ == "__main__":
    shots_df, stats_df = fetch_all_data(use_cache=True)
    if not stats_df.empty:
        print(f"Stats Shape: {stats_df.shape}")
        print(stats_df.head())
