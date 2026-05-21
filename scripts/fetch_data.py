import sys
import os
import pandas as pd
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def main():
    from src.data_acquisition import STATSBOMB_COMPETITIONS, fetch_matches_for_competition, process_match_events

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    all_stats = []

    for comp_name, ids in STATSBOMB_COMPETITIONS.items():
        print(f"Fetching: {comp_name}", flush=True)
        matches = fetch_matches_for_competition(ids["competition_id"], ids["season_id"])
        if matches.empty:
            continue
            
        print(f"  Found {len(matches)} matches", flush=True)
        for idx, row in matches.iterrows():
            try:
                shots, stats = process_match_events(row["match_id"])
                if not stats.empty:
                    stats["competition"] = comp_name
                    all_stats.append(stats)
            except Exception as e:
                print("Error:", e, flush=True)
                
            if (idx + 1) % 10 == 0:
                print(f"  {idx+1}/{len(matches)}", flush=True)
                    
    stats_df = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame()
    print(f"Total stats: {len(stats_df)}", flush=True)
    stats_df.to_parquet(os.path.join(data_dir, "player_match_stats.parquet"), index=False)
    print("Saved!", flush=True)

if __name__ == "__main__":
    main()
