"""Standalone regularized XGBoost trainer (chronological walk-forward, bug-fixed)."""

from __future__ import annotations

import os

from src.config import FEATURE_COLUMNS, PROCESSED_DATA_PATH, TARGET_COLUMN, XGB_MODEL_PATH
from src.models.evaluate import (
    benchmark_market_odds,
    compute_sample_weights,
    encode_targets,
    evaluate_predictions,
    format_metrics_table,
    normalize_probs,
    walk_forward_season_splits,
)
from src.models.train_ensemble import _load_clean_training_df, fit_regularized_xgb


def train(data_path: str = PROCESSED_DATA_PATH, model_path: str = XGB_MODEL_PATH) -> None:
    """Evaluate regularized XGBoost via chronological holdout and save JSON model."""
    df = _load_clean_training_df(data_path)
    splits = walk_forward_season_splits(df, min_train_seasons=2, max_eval_seasons=1)
    test_season, train_idx, test_idx = splits[-1]

    train_df = df.loc[train_idx]
    test_df = df.loc[test_idx]
    X_tr, y_tr = train_df[FEATURE_COLUMNS], encode_targets(train_df[TARGET_COLUMN])
    X_te, y_te = test_df[FEATURE_COLUMNS], encode_targets(test_df[TARGET_COLUMN])
    w_tr = compute_sample_weights(train_df, ref_date=test_df["Date"].min())

    print(f"Evaluating Regularized XGBoost on holdout season {test_season} (train={len(train_df)}, test={len(test_df)})...")
    model = fit_regularized_xgb(X_tr, y_tr, sample_weight=w_tr)
    probs = normalize_probs(model.predict_proba(X_te))

    rows = [("Regularized XGBoost", evaluate_predictions(y_te, probs))]
    for bm_name, bm_metrics in benchmark_market_odds(test_df, y_te).items():
        rows.append((bm_name, bm_metrics))
    print(format_metrics_table(rows))

    # Refit on 100% of data for deployment
    w_full = compute_sample_weights(df, ref_date=df["Date"].max())
    full_model = fit_regularized_xgb(df[FEATURE_COLUMNS], encode_targets(df[TARGET_COLUMN]), sample_weight=w_full)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    full_model.save_model(model_path)
    print(f"\nSaved XGBoost model to {model_path}")


if __name__ == "__main__":
    train()
