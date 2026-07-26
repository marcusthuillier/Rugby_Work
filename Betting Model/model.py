"""
model.py
Trains the live match-outcome model on the FULL feature history (not a
walk-forward slice like backtest.py) and saves it for predict.py to load.

This replaces the old workflow where predict.py pointed at model_xgb.json/
calibrator.pkl in archive/superseded_model/ -- weights from a script that was
removed from git history, frozen at whatever data it was last trained on (see
README's "frozen, unmaintained model" note). This script is the live
replacement: re-run it any time features.csv is refreshed to keep predict.py
current.

Two models are trained (same set backtest.py compares):
  - XGBoost (calibrated)   -- saved to data/output/model_xgb.json + calibrator_xgb.pkl
  - Logistic Regression    -- saved to data/output/model_lr.pkl

Calibration fix vs. backtest.py: CalibratedClassifierCV is fit with cv=5
(proper cross-validated calibration) instead of cv="prefit" on the same data
the base model trained on, which would understate calibration error for a
model that's about to be used for real, un-backtested predictions.

Run from this directory: python model.py (requires data/output/features.csv
from features.py)
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

FEATURES_PATH = os.path.join("data", "output", "features.csv")
OUT_DIR = os.path.join("data", "output")

FEATURE_COLS = [
    "elo_diff",
    "home_prob_elo",
    "home_form_5",
    "home_form_10",
    "away_form_5",
    "away_form_10",
    "home_elo_momentum",
    "away_elo_momentum",
    "h2h_home_winrate",
    "h2h_n_games",
    "rankings_weight",
    "home_experience",
    "away_experience",
    "home_rest_days",
    "away_rest_days",
    "home_margin_form_5",
    "away_margin_form_5",
    "home_home_form_5",
    "away_away_form_5",
]
TARGET = "home_win"


def main():
    print("Loading features.csv...")
    df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    df = df.dropna(subset=FEATURE_COLS + [TARGET]).sort_values("Date").reset_index(drop=True)
    print(f"{len(df):,} games available ({df['Date'].min().date()} to {df['Date'].max().date()})")

    X = df[FEATURE_COLS].astype(float).values
    y = df[TARGET].astype(int).values

    print("\nFitting final XGBoost on full history...")
    scale_pos_weight = max((y == 0).sum() / max((y == 1).sum(), 1), 0.1)
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    xgb_model.fit(X, y)

    # cv=5 (not "prefit" on the training data) so calibration error is honestly
    # cross-validated rather than measured on data the base model already saw.
    xgb_cal = CalibratedClassifierCV(xgb_model, method="isotonic", cv=5)
    xgb_cal.fit(X, y)

    print("Fitting final Logistic Regression on full history...")
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced")),
    ])
    lr_pipe.fit(X, y)

    print("\nCross-validated in-sample diagnostics (5-fold, honest estimate of live performance)...")
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    xgb_cv_proba = cross_val_predict(xgb_model, X, y, cv=cv, method="predict_proba")[:, 1]
    lr_cv_proba = cross_val_predict(lr_pipe, X, y, cv=cv, method="predict_proba")[:, 1]

    metrics = {
        "n_games": int(len(df)),
        "date_range": [str(df["Date"].min().date()), str(df["Date"].max().date())],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_cols": FEATURE_COLS,
        "xgb_cv_accuracy": float(accuracy_score(y, (xgb_cv_proba >= 0.5).astype(int))),
        "xgb_cv_brier": float(brier_score_loss(y, xgb_cv_proba)),
        "xgb_cv_logloss": float(log_loss(y, xgb_cv_proba)),
        "lr_cv_accuracy": float(accuracy_score(y, (lr_cv_proba >= 0.5).astype(int))),
        "lr_cv_brier": float(brier_score_loss(y, lr_cv_proba)),
        "lr_cv_logloss": float(log_loss(y, lr_cv_proba)),
        "elo_baseline_accuracy": float(accuracy_score(y, (df["home_prob_elo"].values >= 0.5).astype(int))),
        "elo_baseline_brier": float(brier_score_loss(y, df["home_prob_elo"].values)),
    }
    print(f"  XGBoost : acc {metrics['xgb_cv_accuracy']*100:.2f}%  Brier {metrics['xgb_cv_brier']:.4f}")
    print(f"  LR      : acc {metrics['lr_cv_accuracy']*100:.2f}%  Brier {metrics['lr_cv_brier']:.4f}")
    print(f"  ELO     : acc {metrics['elo_baseline_accuracy']*100:.2f}%  Brier {metrics['elo_baseline_brier']:.4f}")

    xgb_model.save_model(os.path.join(OUT_DIR, "model_xgb.json"))
    with open(os.path.join(OUT_DIR, "calibrator_xgb.pkl"), "wb") as f:
        pickle.dump(xgb_cal, f)
    with open(os.path.join(OUT_DIR, "model_lr.pkl"), "wb") as f:
        pickle.dump(lr_pipe, f)
    with open(os.path.join(OUT_DIR, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model_xgb.json, calibrator_xgb.pkl, model_lr.pkl, model_meta.json -> {OUT_DIR}/")
    print("Re-run this script any time features.py is refreshed with new results.")


if __name__ == "__main__":
    main()
