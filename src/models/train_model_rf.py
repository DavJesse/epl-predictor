"""Constrained Random Forest baseline trainer (chronological holdout, bug-fixed).

Note: On noisy EPL match data, the Dixon-Coles + Regularized LogReg + Regularized XGBoost
ensemble (`src/models/train_ensemble.py`) is the recommended production model. This script
provides an honest, depth-constrained Random Forest baseline for comparison.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.config import FEATURE_COLUMNS, PROCESSED_DATA_PATH, RANDOM_SEED, TARGET_COLUMN
from src.models.evaluate import (
    benchmark_market_odds,
    compute_sample_weights,
    encode_targets,
    evaluate_predictions,
    format_metrics_table,
    normalize_probs,
    walk_forward_season_splits,
)
from src.models.train_ensemble import _load_clean_training_df


def train(data_path: str = PROCESSED_DATA_PATH) -> RandomForestClassifier:
    """Evaluate a regularized Random Forest baseline on the latest chronological season."""
    df = _load_clean_training_df(data_path)
    splits = walk_forward_season_splits(df, min_train_seasons=2, max_eval_seasons=1)
    test_season, train_idx, test_idx = splits[-1]

    train_df = df.loc[train_idx]
    test_df = df.loc[test_idx]
    X_tr, y_tr = train_df[FEATURE_COLUMNS], encode_targets(train_df[TARGET_COLUMN])
    X_te, y_te = test_df[FEATURE_COLUMNS], encode_targets(test_df[TARGET_COLUMN])
    w_tr = compute_sample_weights(train_df, ref_date=test_df["Date"].min())

    # Constrain depth and leaf size to prevent severe overfitting on noisy match features
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=20,
        max_features="sqrt",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr)
    probs = normalize_probs(model.predict_proba(X_te))

    print(f"Regularized Random Forest Baseline (holdout season {test_season}, n={len(test_df)}):")
    rows = [("Constrained Random Forest", evaluate_predictions(y_te, probs))]
    for bm_name, bm_metrics in benchmark_market_odds(test_df, y_te).items():
        rows.append((bm_name, bm_metrics))
    print(format_metrics_table(rows))
    return model


if __name__ == "__main__":
    train()
