"""
train_model.py — End-to-end pipeline to fetch data, engineer features,
train the xG model, and generate evaluation artifacts.

Usage:
    python train_model.py
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_acquisition import fetch_all_shot_events
from src.feature_engineering import engineer_features, engineer_psxg_features
from src.model import train_xg_model
from src.spatial_analysis import generate_xg_heatmap
from src.visualizations import (plot_calibration, plot_roc,
                                 plot_feature_importance, plot_xg_heatmap)
from config import DATA_CACHE_DIR


def main():
    print("=" * 60)
    print("  FIFA World Cup 2026 — xG Model Training Pipeline")
    print("=" * 60)

    # ── Step 1: Data Acquisition ──
    print("\n[1/5] Fetching shot event data from StatsBomb...")
    shots_df = fetch_all_shot_events(use_cache=False)

    if shots_df.empty:
        print("ERROR: No data fetched. Check your internet connection.")
        return

    print(f"  Total shots: {len(shots_df)}")
    print(f"  Competitions: {shots_df['competition'].nunique()}")
    print(f"  Teams: {shots_df['team'].nunique()}")

    # ── Step 2: Feature Engineering ──
    print("\n[2/5] Engineering features...")
    X, y, enriched_df = engineer_features(shots_df)

    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Goals: {y.sum()} ({100*y.mean():.1f}%)")
    print(f"  Features: {list(X.columns)}")

    # ── Step 3: Model Training ──
    print("\n[3/5] Training XGBoost classifier...")
    results = train_xg_model(X, y, calibrate=True)

    print(f"\n  --- Model Performance ---")
    print(f"  Log Loss:  {results['metrics']['log_loss']:.4f}")
    print(f"  ROC-AUC:   {results['metrics']['roc_auc']:.4f}")

    # ── Step 4: Generate xG Heatmap ──
    print("\n[4/5] Generating spatial xG heatmap...")
    heatmap_data = generate_xg_heatmap(results["model"], resolution=1.0)
    print(f"  Heatmap grid shape: {heatmap_data['xg_grid'].shape}")

    # ── Step 5: Save Evaluation Plots ──
    print("\n[5/5] Saving evaluation plots...")
    os.makedirs(os.path.join(DATA_CACHE_DIR, "plots"), exist_ok=True)

    fig_cal = plot_calibration(results["y_test"], results["y_pred_proba"])
    fig_cal.savefig(os.path.join(DATA_CACHE_DIR, "plots", "calibration.png"),
                    dpi=150, bbox_inches="tight")

    fig_roc = plot_roc(results["y_test"], results["y_pred_proba"])
    fig_roc.savefig(os.path.join(DATA_CACHE_DIR, "plots", "roc_curve.png"),
                    dpi=150, bbox_inches="tight")

    fig_imp = plot_feature_importance(results["feature_importance"])
    fig_imp.savefig(os.path.join(DATA_CACHE_DIR, "plots", "feature_importance.png"),
                    dpi=150, bbox_inches="tight")

    fig_hm = plot_xg_heatmap(heatmap_data)
    fig_hm.savefig(os.path.join(DATA_CACHE_DIR, "plots", "xg_heatmap.png"),
                   dpi=150, bbox_inches="tight")

    # Save enriched data with predictions for dashboard
    enriched_df["predicted_xg"] = np.nan
    test_indices = results["X_test"].index
    enriched_df.loc[test_indices, "predicted_xg"] = results["y_pred_proba"]

    # For training set, predict too
    train_preds = results["model"].predict_proba(results["X_train"])[:, 1]
    enriched_df.loc[results["X_train"].index, "predicted_xg"] = train_preds

    # ── Step 3.5: Train PSxG Model ──
    print("\n[3.5/5] Training PSxG (Post-Shot xG) classifier...")
    X_psxg, y_psxg, df_psxg = engineer_psxg_features(enriched_df)
    
    if X_psxg is not None and not X_psxg.empty:
        print(f"  PSxG Feature matrix shape: {X_psxg.shape}")
        print(f"  PSxG Goals: {y_psxg.sum()} ({100*y_psxg.mean():.1f}%)")
        psxg_save_path = os.path.join(DATA_CACHE_DIR, "psxg_model.joblib")
        psxg_results = train_xg_model(X_psxg, y_psxg, calibrate=True, save_path=psxg_save_path)
        
        # Predict PSxG
        enriched_df["predicted_psxg"] = np.nan
        # Re-predict for all shots on target
        preds = psxg_results["model"].predict_proba(X_psxg)[:, 1]
        enriched_df.loc[df_psxg.index, "predicted_psxg"] = preds
    else:
        print("  WARNING: Could not engineer PSxG features.")
        enriched_df["predicted_psxg"] = np.nan

    # Drop freeze frame column (not serializable to parquet easily)
    save_cols = [c for c in enriched_df.columns if c != "shot_freeze_frame"]
    enriched_df[save_cols].to_parquet(
        os.path.join(DATA_CACHE_DIR, "enriched_shots.parquet"), index=False
    )

    # Save feature importance
    results["feature_importance"].to_csv(
        os.path.join(DATA_CACHE_DIR, "feature_importance.csv")
    )

    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print(f"  Model:     {os.path.join(DATA_CACHE_DIR, 'xg_model.joblib')}")
    print(f"  Data:      {os.path.join(DATA_CACHE_DIR, 'enriched_shots.parquet')}")
    print(f"  Plots:     {os.path.join(DATA_CACHE_DIR, 'plots/')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
