"""Walk-forward training, calibration, ensembling, and pure-JSON model persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.config import (
    CLASS_LABELS,
    ENSEMBLE_BUNDLE_PATH,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_PATH,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
    TARGET_COLUMN,
    XGB_MODEL_PATH,
)
from src.features.build_features import build_and_save_features
from src.models.dixon_coles import DixonColesModel
from src.models.evaluate import (
    benchmark_market_odds,
    benchmark_over_under_odds,
    compute_sample_weights,
    encode_targets,
    evaluate_binary_predictions,
    evaluate_predictions,
    format_binary_metrics_table,
    format_metrics_table,
    normalize_probs,
    simulate_ev_betting,
    walk_forward_season_splits,
)


class JsonLogisticModel:
    """L2-regularized multinomial logistic regression with pure-JSON serialization."""

    def __init__(self, c_reg: float = 0.08) -> None:
        self.c_reg = float(c_reg)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "JsonLogisticModel":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.to_numpy(dtype=float))
        clf = LogisticRegression(
            C=self.c_reg,
            max_iter=1000,
            random_state=RANDOM_SEED,
        )
        clf.fit(X_scaled, y, sample_weight=sample_weight)

        self.mean_ = scaler.mean_.astype(float)
        self.scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(float)
        self.coef_ = clf.coef_.astype(float)
        self.intercept_ = clf.intercept_.astype(float)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("JsonLogisticModel must be fitted before calling predict_proba.")
        X_arr = X.to_numpy(dtype=float)
        X_scaled = (X_arr - self.mean_) / self.scale_
        logits = X_scaled @ self.coef_.T + self.intercept_
        return normalize_probs(softmax(logits, axis=1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "c_reg": self.c_reg,
            "mean": self.mean_.tolist() if self.mean_ is not None else [],
            "scale": self.scale_.tolist() if self.scale_ is not None else [],
            "coef": self.coef_.tolist() if self.coef_ is not None else [],
            "intercept": self.intercept_.tolist() if self.intercept_ is not None else [],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JsonLogisticModel":
        m = cls(c_reg=float(data.get("c_reg", 0.08)))
        m.mean_ = np.asarray(data["mean"], dtype=float)
        m.scale_ = np.asarray(data["scale"], dtype=float)
        m.coef_ = np.asarray(data["coef"], dtype=float)
        m.intercept_ = np.asarray(data["intercept"], dtype=float)
        return m


def fit_regularized_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
    val_fraction: float = 0.15,
) -> xgb.XGBClassifier:
    """Fit a strongly regularized XGBoost classifier with chronological early stopping."""
    n = len(X_train)
    split_idx = int(n * (1.0 - val_fraction))

    # Ensure validation tail contains all 3 classes before enabling early stopping
    use_es = split_idx >= 100 and len(np.unique(y_train[split_idx:])) == 3

    if use_es:
        model = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=2,
            min_child_weight=15,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=6.0,
            reg_alpha=1.0,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            early_stopping_rounds=25,
            random_state=RANDOM_SEED,
        )
        w_tr = sample_weight[:split_idx] if sample_weight is not None else None
        w_va = sample_weight[split_idx:] if sample_weight is not None else None
        model.fit(
            X_train.iloc[:split_idx],
            y_train[:split_idx],
            sample_weight=w_tr,
            eval_set=[(X_train.iloc[split_idx:], y_train[split_idx:])],
            sample_weight_eval_set=[w_va] if w_va is not None else None,
            verbose=False,
        )
        best_trees = max(int(getattr(model, "best_iteration", 80)) + 1, 30)
    else:
        best_trees = 100

    # Refit on full training slice using the validated tree count
    final_model = xgb.XGBClassifier(
        n_estimators=best_trees,
        learning_rate=0.03,
        max_depth=2,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=6.0,
        reg_alpha=1.0,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
    )
    final_model.fit(X_train, y_train, sample_weight=sample_weight, verbose=False)
    return final_model


def blend_and_calibrate(
    probs_list: list[np.ndarray],
    weights: Sequence[float],
    temperature: float = 1.0,
) -> np.ndarray:
    """Linearly blend probability matrices and apply temperature scaling in log-space."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    blended = np.zeros_like(probs_list[0], dtype=float)
    for wi, pi in zip(w, probs_list):
        blended += wi * normalize_probs(pi)
    blended = normalize_probs(blended)

    temp = max(float(temperature), 0.25)
    logits = np.log(blended) / temp
    return normalize_probs(softmax(logits, axis=1))


def optimize_blend_and_temperature(
    oof_probs_list: list[np.ndarray],
    y_true: np.ndarray,
) -> tuple[list[float], float]:
    """Optimize convex blend weights and temperature on out-of-fold predictions via Log-Loss."""
    n_models = len(oof_probs_list)

    def objective(params: np.ndarray) -> float:
        raw_w = params[:n_models]
        w = softmax(raw_w)
        temp = float(np.exp(params[n_models]))
        p = blend_and_calibrate(oof_probs_list, w, temperature=temp)
        # Mild entropy-like L2 prior on logits/temperature prevents overfitting on small OOF sets
        reg = 0.002 * float(np.sum(raw_w ** 2)) + 0.005 * float(params[n_models] ** 2)
        return float(log_loss(y_true, p, labels=[0, 1, 2])) + reg

    x0 = np.zeros(n_models + 1, dtype=float)
    bounds = [(-3.0, 3.0)] * n_models + [(-0.7, 0.7)]  # T in [~0.5, ~2.0]
    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)

    opt_w = softmax(res.x[:n_models]).tolist()
    opt_temp = float(np.exp(res.x[n_models]))
    return opt_w, opt_temp


class CalibratedEnsemble:
    """Production ensemble combining Dixon-Coles + Regularized LogReg + Regularized XGBoost."""

    def __init__(
        self,
        dixon_coles: DixonColesModel,
        logreg: JsonLogisticModel,
        xgb_model: xgb.XGBClassifier,
        blend_weights: list[float],
        temperature: float,
        feature_columns: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.dixon_coles = dixon_coles
        self.logreg = logreg
        self.xgb_model = xgb_model
        self.blend_weights = [float(w) for w in blend_weights]
        self.temperature = float(temperature)
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.metadata = metadata or {}

    def _validate_features(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Feature DataFrame is missing required columns: {missing}")
        return X[self.feature_columns]

    def predict_fixture(
        self,
        feature_df: pd.DataFrame,
        home_team: str,
        away_team: str,
        no_fans: bool = False,
    ) -> dict[str, Any]:
        """Predict calibrated 1X2 probabilities, component breakdown, and Dixon-Coles scorelines."""
        X_valid = self._validate_features(feature_df)
        dc_details = self.dixon_coles.predict_match_details(
            home_team, away_team, no_fans=no_fans
        )
        p_dc = dc_details["probs_adh"].reshape(1, 3)
        p_lr = self.logreg.predict_proba(X_valid)
        p_xgb = normalize_probs(self.xgb_model.predict_proba(X_valid))

        p_ens = blend_and_calibrate(
            [p_dc, p_lr, p_xgb],
            self.blend_weights,
            temperature=self.temperature,
        )[0]

        return {
            "probs": dict(zip(CLASS_LABELS, p_ens.tolist())),
            "components": {
                "dixon_coles": dict(zip(CLASS_LABELS, p_dc[0].tolist())),
                "logistic_regression": dict(zip(CLASS_LABELS, p_lr[0].tolist())),
                "xgboost": dict(zip(CLASS_LABELS, p_xgb[0].tolist())),
            },
            "expected_home_goals": dc_details["expected_home_goals"],
            "expected_away_goals": dc_details["expected_away_goals"],
            "over_2_5": dc_details["over_2_5"],
            "btts": dc_details["btts"],
            "top_scorelines": dc_details["top_scorelines"],
        }

    def save(
        self,
        bundle_path: str = ENSEMBLE_BUNDLE_PATH,
        xgb_path: str = XGB_MODEL_PATH,
        schema_path: str = FEATURE_SCHEMA_PATH,
    ) -> None:
        """Persist ensemble using strictly JSON formats (zero pickle deserialization risk)."""
        os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
        self.xgb_model.save_model(xgb_path)

        bundle_payload = {
            "format_version": 2,
            "class_labels": CLASS_LABELS,
            "feature_columns": self.feature_columns,
            "blend_weights": {
                "dixon_coles": self.blend_weights[0],
                "logistic_regression": self.blend_weights[1],
                "xgboost": self.blend_weights[2],
            },
            "temperature": self.temperature,
            "xgb_model_filename": os.path.basename(xgb_path),
            "dixon_coles": self.dixon_coles.to_dict(),
            "logistic_regression": self.logreg.to_dict(),
            "metadata": self.metadata,
        }
        with open(bundle_path, "w", encoding="utf-8") as f:
            json.dump(bundle_payload, f, indent=2)

        schema_payload = {
            "feature_columns": self.feature_columns,
            "class_labels": CLASS_LABELS,
            "metadata": self.metadata,
        }
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(schema_payload, f, indent=2)

    @classmethod
    def load(
        cls,
        bundle_path: str = ENSEMBLE_BUNDLE_PATH,
        xgb_path: str | None = None,
    ) -> "CalibratedEnsemble":
        """Load ensemble safely from pure JSON files."""
        with open(bundle_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        resolved_xgb = xgb_path or os.path.join(
            os.path.dirname(bundle_path),
            os.path.basename(payload["xgb_model_filename"]),
        )
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(resolved_xgb)

        dc_model = DixonColesModel.from_dict(payload["dixon_coles"])
        lr_model = JsonLogisticModel.from_dict(payload["logistic_regression"])
        bw = payload["blend_weights"]
        weights = [bw["dixon_coles"], bw["logistic_regression"], bw["xgboost"]]

        return cls(
            dixon_coles=dc_model,
            logreg=lr_model,
            xgb_model=xgb_model,
            blend_weights=weights,
            temperature=float(payload["temperature"]),
            feature_columns=list(payload["feature_columns"]),
            metadata=payload.get("metadata", {}),
        )


def _load_clean_training_df(data_path: str = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load processed features, dropping NaNs ONLY on required model columns (never bookmaker cols)."""
    if not os.path.exists(data_path):
        df = build_and_save_features(processed_path=data_path)
    else:
        df = pd.read_csv(data_path, low_memory=False)
        # Rebuild if schema changed from legacy 6-feature file
        if not all(c in df.columns for c in FEATURE_COLUMNS):
            df = build_and_save_features(processed_path=data_path)

    df["Date"] = pd.to_datetime(df["Date"])
    df["season_id"] = df["season_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4)
    # CRITICAL FIX: only drop rows missing required features or target, never unused odds columns
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)
    return df


def run_walk_forward_backtest(
    data_path: str = PROCESSED_DATA_PATH,
    min_train_seasons: int = 2,
    max_eval_seasons: int | None = 4,
    refit_dc_days: int = 28,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run strictly chronological expanding-window walk-forward evaluation across seasons."""
    df = _load_clean_training_df(data_path)
    splits = walk_forward_season_splits(
        df,
        min_train_seasons=min_train_seasons,
        max_eval_seasons=max_eval_seasons,
    )

    oof_y: list[np.ndarray] = []
    oof_dc: list[np.ndarray] = []
    oof_over_25: list[np.ndarray] = []
    oof_btts: list[np.ndarray] = []
    oof_lr: list[np.ndarray] = []
    oof_xgb: list[np.ndarray] = []
    oof_ens: list[np.ndarray] = []
    oof_prior: list[np.ndarray] = []
    oof_df_parts: list[pd.DataFrame] = []
    season_reports: dict[str, Any] = {}

    default_weights = [0.35, 0.40, 0.25]
    default_temp = 1.0

    for fold_i, (test_season, train_idx, test_idx) in enumerate(splits):
        train_df = df.loc[train_idx]
        test_df = df.loc[test_idx]

        X_tr, y_tr = train_df[FEATURE_COLUMNS], encode_targets(train_df[TARGET_COLUMN])
        X_te, y_te = test_df[FEATURE_COLUMNS], encode_targets(test_df[TARGET_COLUMN])
        w_tr = compute_sample_weights(train_df, ref_date=test_df["Date"].min())

        # 0. Naive training-prior baseline
        priors = np.bincount(y_tr, minlength=3).astype(float)
        priors = priors / priors.sum()
        p_prior = np.tile(priors, (len(y_te), 1))

        # 1. Dixon-Coles (periodically refit strictly on past dates)
        dc = DixonColesModel()
        dc_wf = dc.predict_walk_forward_full(train_df, test_df, refit_interval_days=refit_dc_days)
        p_dc = dc_wf["probs_adh"]

        # 2. Regularized Multinomial Logistic Regression
        lr = JsonLogisticModel(c_reg=0.08).fit(X_tr, y_tr, sample_weight=w_tr)
        p_lr = lr.predict_proba(X_te)

        # 3. Regularized XGBoost
        xgb_m = fit_regularized_xgb(X_tr, y_tr, sample_weight=w_tr)
        p_xgb = normalize_probs(xgb_m.predict_proba(X_te))

        # 4. Leak-free Ensemble: fit blend weights & temperature ONLY on earlier OOF seasons
        if fold_i == 0:
            fold_w, fold_t = default_weights, default_temp
        else:
            prev_y = np.concatenate(oof_y)
            prev_dc = np.vstack(oof_dc)
            prev_lr = np.vstack(oof_lr)
            prev_xgb = np.vstack(oof_xgb)
            fold_w, fold_t = optimize_blend_and_temperature([prev_dc, prev_lr, prev_xgb], prev_y)

        p_ens = blend_and_calibrate([p_dc, p_lr, p_xgb], fold_w, temperature=fold_t)

        oof_y.append(y_te)
        oof_dc.append(p_dc)
        oof_over_25.append(dc_wf["over_2_5"])
        oof_btts.append(dc_wf["btts"])
        oof_lr.append(p_lr)
        oof_xgb.append(p_xgb)
        oof_ens.append(p_ens)
        oof_prior.append(p_prior)
        oof_df_parts.append(test_df)

        season_reports[test_season] = {
            "weights": [round(float(x), 3) for x in fold_w],
            "temperature": round(float(fold_t), 3),
            "prior": evaluate_predictions(y_te, p_prior),
            "dixon_coles": evaluate_predictions(y_te, p_dc),
            "logistic_regression": evaluate_predictions(y_te, p_lr),
            "xgboost": evaluate_predictions(y_te, p_xgb),
            "ensemble": evaluate_predictions(y_te, p_ens),
            "market": benchmark_market_odds(test_df, y_te),
        }

        if verbose:
            print(f"\n=== Walk-Forward Season {test_season} (train={len(train_df)}, test={len(test_df)}) ===")
            rows = [
                ("Naive Priors", season_reports[test_season]["prior"]),
                ("Dixon-Coles (Poisson)", season_reports[test_season]["dixon_coles"]),
                ("Regularized Logistic Reg", season_reports[test_season]["logistic_regression"]),
                ("Regularized XGBoost", season_reports[test_season]["xgboost"]),
                ("Calibrated Ensemble", season_reports[test_season]["ensemble"]),
            ]
            for bm_name, bm_metrics in season_reports[test_season]["market"].items():
                rows.append((bm_name, bm_metrics))
            print(format_metrics_table(rows))

    # Aggregate across all walk-forward evaluation seasons
    all_y = np.concatenate(oof_y)
    all_dc = np.vstack(oof_dc)
    all_over_25 = np.concatenate(oof_over_25)
    all_btts = np.concatenate(oof_btts)
    all_lr = np.vstack(oof_lr)
    all_xgb = np.vstack(oof_xgb)
    all_ens = np.vstack(oof_ens)
    all_prior = np.vstack(oof_prior)
    all_df = pd.concat(oof_df_parts, ignore_index=True)

    y_over_25 = ((all_df["FTHG"].to_numpy(dtype=int) + all_df["FTAG"].to_numpy(dtype=int)) >= 3).astype(int)
    y_btts = ((all_df["FTHG"].to_numpy(dtype=int) >= 1) & (all_df["FTAG"].to_numpy(dtype=int) >= 1)).astype(int)

    goal_market_benchmarks = {
        "over_under_2_5": {
            "dixon_coles": evaluate_binary_predictions(y_over_25, all_over_25),
            "market": benchmark_over_under_odds(all_df, y_over_25),
        },
        "btts": {
            "dixon_coles": evaluate_binary_predictions(y_btts, all_btts),
        },
    }

    agg_metrics = {
        "prior": evaluate_predictions(all_y, all_prior),
        "dixon_coles": evaluate_predictions(all_y, all_dc),
        "logistic_regression": evaluate_predictions(all_y, all_lr),
        "xgboost": evaluate_predictions(all_y, all_xgb),
        "ensemble": evaluate_predictions(all_y, all_ens),
        "market": benchmark_market_odds(all_df, all_y),
        "goal_markets": goal_market_benchmarks,
    }

    ev_sim = simulate_ev_betting(all_df, all_ens, odds_cols=("AvgA", "AvgD", "AvgH"), ev_threshold=0.05)

    # Optimal production weights learned across all OOF seasons
    final_weights, final_temp = optimize_blend_and_temperature([all_dc, all_lr, all_xgb], all_y)

    if verbose:
        print(f"\n=== AGGREGATE WALK-FORWARD RESULTS ({len(all_y)} matches across {len(splits)} seasons) ===")
        agg_rows = [
            ("Naive Priors", agg_metrics["prior"]),
            ("Dixon-Coles (Poisson)", agg_metrics["dixon_coles"]),
            ("Regularized Logistic Reg", agg_metrics["logistic_regression"]),
            ("Regularized XGBoost", agg_metrics["xgboost"]),
            ("Calibrated Ensemble", agg_metrics["ensemble"]),
        ]
        for bm_name, bm_metrics in agg_metrics["market"].items():
            agg_rows.append((bm_name, bm_metrics))
        print(format_metrics_table(agg_rows))

        print(f"\n=== WALK-FORWARD GOAL MARKETS (OVER/UNDER 2.5 & BTTS, {len(all_y)} matches) ===")
        goal_rows = [
            ("Dixon-Coles Over/Under 2.5", goal_market_benchmarks["over_under_2_5"]["dixon_coles"]),
        ]
        for bm_name, bm_metrics in goal_market_benchmarks["over_under_2_5"]["market"].items():
            goal_rows.append((bm_name, bm_metrics))
        goal_rows.append(("Dixon-Coles BTTS", goal_market_benchmarks["btts"]["dixon_coles"]))
        print(format_binary_metrics_table(goal_rows))
        print(
            f"\nLearned Ensemble Weights: DC={final_weights[0]:.3f}, "
            f"LogReg={final_weights[1]:.3f}, XGB={final_weights[2]:.3f} | Temp={final_temp:.3f}"
        )
        print(
            f"EV Betting Simulation (Avg Market Odds, EV > 5%): "
            f"bets={ev_sim['bets']}, hit_rate={ev_sim['hit_rate']:.1%}, "
            f"flat_profit={ev_sim['flat_profit']:+.2f}u (ROI={ev_sim['flat_roi']:+.2%}), "
            f"1/4-Kelly bankroll={ev_sim['kelly_final_bankroll']:.3f}x"
        )

    return {
        "seasons": season_reports,
        "aggregate": agg_metrics,
        "ev_simulation": ev_sim,
        "final_weights": final_weights,
        "final_temperature": final_temp,
        "df": df,
    }


def train_and_save_ensemble(
    data_path: str = PROCESSED_DATA_PATH,
    bundle_path: str = ENSEMBLE_BUNDLE_PATH,
    xgb_path: str = XGB_MODEL_PATH,
    schema_path: str = FEATURE_SCHEMA_PATH,
    verbose: bool = True,
) -> CalibratedEnsemble:
    """Run walk-forward CV to tune blend/calibration, then refit final models on 100% of data."""
    backtest = run_walk_forward_backtest(data_path=data_path, verbose=verbose)
    df: pd.DataFrame = backtest["df"]

    X_full = df[FEATURE_COLUMNS]
    y_full = encode_targets(df[TARGET_COLUMN])
    w_full = compute_sample_weights(df, ref_date=df["Date"].max())

    if verbose:
        print(f"\nFitting final production ensemble on all {len(df)} matches...")

    dc_final = DixonColesModel().fit(df, ref_date=df["Date"].max())
    lr_final = JsonLogisticModel(c_reg=0.08).fit(X_full, y_full, sample_weight=w_full)
    xgb_final = fit_regularized_xgb(X_full, y_full, sample_weight=w_full)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train_matches": int(len(df)),
        "seasons_covered": sorted(df["season_id"].astype(str).unique().tolist()),
        "latest_match_date": str(df["Date"].max().date()),
        "walk_forward_aggregate": backtest["aggregate"]["ensemble"],
        "walk_forward_market": backtest["aggregate"]["market"],
        "walk_forward_goal_markets": backtest["aggregate"]["goal_markets"],
    }

    ensemble = CalibratedEnsemble(
        dixon_coles=dc_final,
        logreg=lr_final,
        xgb_model=xgb_final,
        blend_weights=backtest["final_weights"],
        temperature=backtest["final_temperature"],
        feature_columns=FEATURE_COLUMNS,
        metadata=metadata,
    )
    os.makedirs(MODELS_DIR, exist_ok=True)
    ensemble.save(bundle_path=bundle_path, xgb_path=xgb_path, schema_path=schema_path)

    if verbose:
        print(f"Saved calibrated ensemble bundle (pure JSON) to {bundle_path}")
        print(f"Saved XGBoost model to {xgb_path}")
        print(f"Saved feature schema to {schema_path}")
    return ensemble


if __name__ == "__main__":
    train_and_save_ensemble()
