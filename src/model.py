"""
model.py — XGBoost xG classifier with class imbalance handling and evaluation.

Trains a binary classifier: P(goal | shot features).
Addresses class imbalance via scale_pos_weight.
Evaluates using Log Loss, ROC-AUC, and calibration curves.
"""

import numpy as np
import pandas as pd
import joblib
import os, sys
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (log_loss, roc_auc_score, roc_curve,
                             classification_report)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_STATE, TEST_SIZE, MODEL_SAVE_PATH


def train_xg_model(X, y, calibrate=True, save_path=None):
    """
    Train XGBoost binary classifier for xG prediction.

    Class imbalance is handled via scale_pos_weight:
        scale_pos_weight = count(negatives) / count(positives)
    This effectively up-weights the minority class (goals) in the loss function.

    Parameters
    ----------
    X : pd.DataFrame  — Feature matrix
    y : pd.Series      — Binary target (1=goal, 0=no goal)
    calibrate : bool   — If True, apply Platt scaling for better probability calibration

    Returns
    -------
    dict with keys: model, X_test, y_test, y_pred_proba, metrics
    """
    if save_path is None:
        save_path = MODEL_SAVE_PATH

    # Train/test split (stratified to preserve goal ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Class imbalance ratio
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    spw = neg_count / pos_count if pos_count > 0 else 1.0
    print(f"  Class balance: {pos_count} goals / {neg_count} non-goals "
          f"(ratio 1:{spw:.1f})")

    # XGBoost with tuned hyperparameters
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=spw,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        verbosity=0,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Optional: Platt scaling calibration
    calibrated_model = None
    if calibrate:
        calibrated_model = CalibratedClassifierCV(model, cv=5, method="sigmoid")
        calibrated_model.fit(X_train, y_train)
        y_pred_calibrated = calibrated_model.predict_proba(X_test)[:, 1]
    else:
        y_pred_calibrated = y_pred_proba

    # Metrics
    ll = log_loss(y_test, y_pred_calibrated)
    auc = roc_auc_score(y_test, y_pred_calibrated)
    print(f"  Log Loss: {ll:.4f}")
    print(f"  ROC-AUC:  {auc:.4f}")

    # Calibration curve data
    prob_true, prob_pred = calibration_curve(y_test, y_pred_calibrated, n_bins=10)

    # ROC curve data
    fpr, tpr, _ = roc_curve(y_test, y_pred_calibrated)

    # Feature importance
    importance = pd.Series(
        model.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    final_model = calibrated_model if calibrate else model
    joblib.dump(final_model, save_path)
    # Also save the raw model for feature importance access
    joblib.dump(model, save_path.replace(".joblib", "_raw.joblib"))
    print(f"  Model saved to {save_path}")

    return {
        "model": final_model,
        "raw_model": model,
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "y_pred_proba": y_pred_calibrated,
        "metrics": {"log_loss": ll, "roc_auc": auc},
        "calibration": {"prob_true": prob_true, "prob_pred": prob_pred},
        "roc": {"fpr": fpr, "tpr": tpr},
        "feature_importance": importance,
    }


def load_model():
    """Load a previously saved model from disk."""
    if os.path.exists(MODEL_SAVE_PATH):
        return joblib.load(MODEL_SAVE_PATH)
    raise FileNotFoundError(f"No model found at {MODEL_SAVE_PATH}")


def load_raw_model():
    """Load the raw (uncalibrated) XGBoost model for feature importance."""
    raw_path = MODEL_SAVE_PATH.replace(".joblib", "_raw.joblib")
    if os.path.exists(raw_path):
        return joblib.load(raw_path)
    raise FileNotFoundError(f"No raw model found at {raw_path}")


def predict_xg(model, X):
    """Predict xG probabilities for new shot data."""
    return model.predict_proba(X)[:, 1]
