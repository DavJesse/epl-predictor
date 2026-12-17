"""Probabilistic evaluation metrics, walk-forward CV splits, market benchmarks, and EV backtesting."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from src.config import (
    CLASS_LABELS,
    COVID_NO_FANS_END,
    COVID_NO_FANS_START,
    COVID_SAMPLE_WEIGHT_MULT,
    LABEL_TO_IDX,
    TIME_DECAY_HALF_LIFE_DAYS,
)

_COVID_START_TS = pd.Timestamp(COVID_NO_FANS_START)
_COVID_END_TS = pd.Timestamp(COVID_NO_FANS_END)


def encode_targets(y_labels: Sequence[str] | pd.Series) -> np.ndarray:
    """Encode string FTR labels ('A', 'D', 'H') into canonical ordinal indices [0, 1, 2]."""
    arr = np.array([LABEL_TO_IDX[str(lbl)] for lbl in y_labels], dtype=int)
    return arr


def normalize_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Clip and row-normalize probability matrix to valid simplex."""
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, eps, 1.0 - eps)
    return p / p.sum(axis=1, keepdims=True)


def ranked_probability_score(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    """Compute mean Ranked Probability Score (RPS) for ordinal outcomes A (0) < D (1) < H (2).

    Lower is better. RPS penalizes predicting Home when Away occurs far more heavily
    than predicting Draw when Away occurs.
    """
    y = np.asarray(y_true_idx, dtype=int)
    p = normalize_probs(probs)
    n, k = p.shape
    obs = np.zeros((n, k), dtype=float)
    obs[np.arange(n), y] = 1.0

    cdf_p = np.cumsum(p, axis=1)[:, :-1]
    cdf_o = np.cumsum(obs, axis=1)[:, :-1]
    rps_per_match = np.sum((cdf_p - cdf_o) ** 2, axis=1) / float(k - 1)
    return float(np.mean(rps_per_match))


def multiclass_brier_score(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared error across all 3 outcome probabilities)."""
    y = np.asarray(y_true_idx, dtype=int)
    p = normalize_probs(probs)
    n, k = p.shape
    obs = np.zeros((n, k), dtype=float)
    obs[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - obs) ** 2, axis=1)))


def expected_calibration_error(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute class-averaged Expected Calibration Error (ECE) over probability bins."""
    y = np.asarray(y_true_idx, dtype=int)
    p = normalize_probs(probs)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    class_eces: list[float] = []

    for c in range(p.shape[1]):
        p_c = p[:, c]
        y_c = (y == c).astype(float)
        ece_c = 0.0
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            if i == n_bins - 1:
                mask = (p_c >= lo) & (p_c <= hi)
            else:
                mask = (p_c >= lo) & (p_c < hi)
            if np.any(mask):
                weight = float(np.mean(mask))
                ece_c += weight * abs(float(np.mean(p_c[mask])) - float(np.mean(y_c[mask])))
        class_eces.append(ece_c)

    return float(np.mean(class_eces))


def evaluate_predictions(y_true_idx: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute full suite of probabilistic and classification metrics."""
    y = np.asarray(y_true_idx, dtype=int)
    p = normalize_probs(probs)
    preds = np.argmax(p, axis=1)

    return {
        "n_matches": int(len(y)),
        "accuracy": float(accuracy_score(y, preds)),
        "log_loss": float(log_loss(y, p, labels=[0, 1, 2])),
        "rps": ranked_probability_score(y, p),
        "brier": multiclass_brier_score(y, p),
        "ece": expected_calibration_error(y, p),
        "mean_pred_draw_prob": float(np.mean(p[:, 1])),
        "actual_draw_rate": float(np.mean(y == 1)),
        "pred_draw_count": int(np.sum(preds == 1)),
        "actual_draw_count": int(np.sum(y == 1)),
    }


def devig_odds(
    df: pd.DataFrame,
    cols: tuple[str, str, str] = ("PSA", "PSD", "PSH"),
) -> tuple[np.ndarray, np.ndarray]:
    """Convert decimal bookmaker odds (A, D, H) to multiplicative de-vigged probabilities.

    Returns (probs_for_valid_rows, boolean_valid_mask).
    """
    if not all(c in df.columns for c in cols):
        return np.empty((0, 3), dtype=float), np.zeros(len(df), dtype=bool)

    odds = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid_mask = np.all(np.isfinite(odds) & (odds > 1.0), axis=1)
    if not np.any(valid_mask):
        return np.empty((0, 3), dtype=float), valid_mask

    inv = 1.0 / odds[valid_mask]
    probs = inv / inv.sum(axis=1, keepdims=True)
    return probs, valid_mask


def benchmark_market_odds(
    df: pd.DataFrame,
    y_true_idx: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate available bookmaker odds benchmarks (Pinnacle opening & market avg)."""
    candidates = [
        ("Pinnacle Opening (PSH/D/A)", ("PSA", "PSD", "PSH")),
        ("Market Avg Opening (AvgH/D/A)", ("AvgA", "AvgD", "AvgH")),
        ("Market Avg Closing (AvgCH/D/A)", ("AvgCA", "AvgCD", "AvgCH")),
        ("Bet365 Opening (B365H/D/A)", ("B365A", "B365D", "B365H")),
    ]
    results: dict[str, dict[str, float]] = {}
    for label, cols in candidates:
        probs, mask = devig_odds(df, cols=cols)
        if len(probs) > 0:
            results[label] = evaluate_predictions(y_true_idx[mask], probs)
    return results


def walk_forward_season_splits(
    df: pd.DataFrame,
    min_train_seasons: int = 2,
    max_eval_seasons: int | None = None,
) -> list[tuple[str, pd.Index, pd.Index]]:
    """Create strictly chronological expanding-window season splits.

    Each tuple is (test_season_id, train_index, test_index).
    """
    seasons = sorted(df["season_id"].astype(str).unique())
    if len(seasons) <= min_train_seasons:
        raise ValueError(
            f"Need at least {min_train_seasons + 1} seasons for walk-forward CV; found {len(seasons)}."
        )

    eval_seasons = seasons[min_train_seasons:]
    if max_eval_seasons is not None and len(eval_seasons) > max_eval_seasons:
        eval_seasons = eval_seasons[-max_eval_seasons:]

    splits: list[tuple[str, pd.Index, pd.Index]] = []
    season_series = df["season_id"].astype(str)
    for test_season in eval_seasons:
        train_idx = df.index[season_series < test_season]
        test_idx = df.index[season_series == test_season]
        if len(train_idx) > 0 and len(test_idx) > 0:
            splits.append((test_season, train_idx, test_idx))
    return splits


def compute_sample_weights(
    df: pd.DataFrame,
    ref_date: pd.Timestamp | None = None,
    half_life_days: float = TIME_DECAY_HALF_LIFE_DAYS,
    covid_mult: float = COVID_SAMPLE_WEIGHT_MULT,
) -> np.ndarray:
    """Compute exponential recency weights with downweighting for behind-closed-doors COVID matches."""
    dates = pd.to_datetime(df["Date"])
    anchor = pd.Timestamp(ref_date) if ref_date is not None else dates.max()
    age_days = np.maximum((anchor - dates).dt.days.to_numpy(dtype=float), 0.0)

    weights = np.power(0.5, age_days / half_life_days)
    covid_mask = (dates >= _COVID_START_TS) & (dates <= _COVID_END_TS)
    weights = np.where(covid_mask.to_numpy(), weights * covid_mult, weights)
    # Normalize mean weight to 1.0 for numerical stability
    return weights / np.mean(weights)


def simulate_ev_betting(
    df: pd.DataFrame,
    probs: np.ndarray,
    odds_cols: tuple[str, str, str] = ("AvgA", "AvgD", "AvgH"),
    ev_threshold: float = 0.03,
    kelly_fraction: float = 0.25,
    max_stake: float = 0.05,
) -> dict[str, float | int]:
    """Simulate flat-stake and fractional-Kelly betting on positive-EV edges only.

    Bets at most one outcome per match (the highest EV exceeding `ev_threshold`).
    """
    if not all(c in df.columns for c in odds_cols):
        return {"bets": 0, "wins": 0, "flat_profit": 0.0, "flat_roi": 0.0, "kelly_final_bankroll": 1.0}

    p = normalize_probs(probs)
    odds_mat = df[list(odds_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y_true = encode_targets(df["FTR"])

    bets = 0
    wins = 0
    flat_profit = 0.0
    bankroll = 1.0
    peak = 1.0
    max_drawdown = 0.0

    for i in range(len(df)):
        row_odds = odds_mat[i]
        if not np.all(np.isfinite(row_odds) & (row_odds > 1.0)):
            continue

        evs = p[i] * row_odds - 1.0
        best_c = int(np.argmax(evs))
        best_ev = float(evs[best_c])
        if best_ev <= ev_threshold:
            continue

        bets += 1
        dec_odds = float(row_odds[best_c])
        full_kelly = best_ev / (dec_odds - 1.0)
        stake_frac = float(np.clip(kelly_fraction * full_kelly, 0.0, max_stake))

        if y_true[i] == best_c:
            wins += 1
            flat_profit += dec_odds - 1.0
            bankroll *= 1.0 + stake_frac * (dec_odds - 1.0)
        else:
            flat_profit -= 1.0
            bankroll *= 1.0 - stake_frac

        peak = max(peak, bankroll)
        drawdown = (peak - bankroll) / peak
        max_drawdown = max(max_drawdown, drawdown)

    return {
        "bets": bets,
        "wins": wins,
        "hit_rate": float(wins / bets) if bets > 0 else 0.0,
        "flat_profit": float(flat_profit),
        "flat_roi": float(flat_profit / bets) if bets > 0 else 0.0,
        "kelly_final_bankroll": float(bankroll),
        "kelly_max_drawdown": float(max_drawdown),
    }


def format_metrics_table(rows: list[tuple[str, dict[str, float]]]) -> str:
    """Format model & benchmark metrics into a clean aligned CLI table."""
    header = (
        f"{'Model / Benchmark':<36} {'N':>5} {'Acc':>7} {'LogLoss':>8} "
        f"{'RPS':>7} {'Brier':>7} {'ECE':>7} {'DrawP':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for name, m in rows:
        lines.append(
            f"{name:<36} {int(m['n_matches']):>5d} {m['accuracy']:>6.2%} "
            f"{m['log_loss']:>8.4f} {m['rps']:>7.4f} {m['brier']:>7.4f} "
            f"{m['ece']:>7.4f} {m['mean_pred_draw_prob']:>6.1%}"
        )
    return "\n".join(lines)


def evaluate_binary_predictions(
    y_true_bin: np.ndarray,
    p_pos: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute binary probabilistic evaluation metrics (Accuracy, Log-Loss, Brier, ECE)."""
    y = np.asarray(y_true_bin, dtype=int)
    p = np.clip(np.asarray(p_pos, dtype=float), 1e-12, 1.0 - 1e-12)
    preds = (p >= 0.5).astype(int)

    brier = float(np.mean((p - y) ** 2))
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))

    return {
        "n_matches": int(len(y)),
        "accuracy": float(accuracy_score(y, preds)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": brier,
        "ece": float(ece),
        "mean_pred_prob": float(np.mean(p)),
        "actual_rate": float(np.mean(y)),
    }


def devig_binary_odds(
    df: pd.DataFrame,
    cols: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 2-way decimal odds (pos_col, neg_col) to de-vigged positive-outcome probabilities."""
    if not all(c in df.columns for c in cols):
        return np.empty(0, dtype=float), np.zeros(len(df), dtype=bool)

    odds = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid_mask = np.all(np.isfinite(odds) & (odds > 1.0), axis=1)
    if not np.any(valid_mask):
        return np.empty(0, dtype=float), valid_mask

    inv = 1.0 / odds[valid_mask]
    p_pos = inv[:, 0] / (inv[:, 0] + inv[:, 1])
    return p_pos, valid_mask


def benchmark_over_under_odds(
    df: pd.DataFrame,
    y_over: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate de-vigged Over/Under 2.5 bookmaker benchmarks from football-data.co.uk CSVs."""
    candidates = [
        ("Market Avg Opening (Avg>2.5/<2.5)", ("Avg>2.5", "Avg<2.5")),
        ("Market Avg Closing (AvgC>2.5/<2.5)", ("AvgC>2.5", "AvgC<2.5")),
        ("Pinnacle Opening (P>2.5/<2.5)", ("P>2.5", "P<2.5")),
        ("Bet365 Opening (B365>2.5/<2.5)", ("B365>2.5", "B365<2.5")),
    ]
    results: dict[str, dict[str, float]] = {}
    for label, cols in candidates:
        p_over, mask = devig_binary_odds(df, cols=cols)
        if len(p_over) > 0:
            results[label] = evaluate_binary_predictions(y_over[mask], p_over)
    return results


def format_binary_metrics_table(rows: list[tuple[str, dict[str, float]]]) -> str:
    """Format binary goal-market benchmark metrics into a clean aligned CLI table."""
    header = (
        f"{'Goal Market / Benchmark':<38} {'N':>5} {'Acc':>7} {'LogLoss':>8} "
        f"{'Brier':>7} {'ECE':>7} {'Pred%':>7} {'Act%':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for name, m in rows:
        lines.append(
            f"{name:<38} {int(m['n_matches']):>5d} {m['accuracy']:>6.2%} "
            f"{m['log_loss']:>8.4f} {m['brier']:>7.4f} {m['ece']:>7.4f} "
            f"{m['mean_pred_prob']:>6.1%} {m['actual_rate']:>6.1%}"
        )
    return "\n".join(lines)
