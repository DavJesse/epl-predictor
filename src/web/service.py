"""In-memory read-only prediction and benchmark service for the FastAPI showcase."""

from __future__ import annotations

import copy
import json
import os
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ENSEMBLE_BUNDLE_PATH,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_PATH,
    RAW_DATA_PATH,
    get_current_season_code,
)
from src.data.loader import load_raw_data
from src.features.build_features import TeamStateTracker
from src.models.train_ensemble import CalibratedEnsemble
from src.predict import compute_ev_report
from src.web.schemas import (
    BenchmarkMetrics,
    BenchmarksResponse,
    BlendWeightsPayload,
    ComponentBreakdown,
    EvAnalysis,
    EvOutcomeRow,
    FairOdds,
    ForecastPayload,
    HealthResponse,
    MatchupInfo,
    OutcomeProbs,
    PredictRequest,
    PredictResponse,
    ScorelineProb,
    TeamSnapshot,
    TeamsResponse,
    TeamSummaryPair,
)

MAX_KELLY_STAKE_CAP = 0.05


class PredictorService:
    """Thread-safe, read-only in-memory service loaded once at startup (<50ms predict latency).

    Never triggers outbound network calls on user requests (prevents SSRF/amplification).
    """

    def __init__(
        self,
        bundle_path: str = ENSEMBLE_BUNDLE_PATH,
        schema_path: str = FEATURE_SCHEMA_PATH,
        raw_path: str = RAW_DATA_PATH,
    ) -> None:
        self.bundle_path = bundle_path
        self.schema_path = schema_path
        self.raw_path = raw_path

        if not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"Ensemble bundle not found at {bundle_path}. Run `python main.py train` first."
            )

        self.ensemble: CalibratedEnsemble = CalibratedEnsemble.load(bundle_path=bundle_path)
        self.history_df: pd.DataFrame = load_raw_data(raw_path)
        if self.history_df.empty:
            raise RuntimeError("Loaded historical match dataset is empty.")

        with open(bundle_path, "r", encoding="utf-8") as f:
            bundle_json: dict[str, Any] = json.load(f)
        self.bundle_weights: dict[str, float] = dict(bundle_json["blend_weights"])
        self.bundle_temperature: float = float(bundle_json["temperature"])

        if os.path.exists(schema_path):
            with open(schema_path, "r", encoding="utf-8") as f:
                self.schema_payload: dict[str, Any] = json.load(f)
        else:
            self.schema_payload = {
                "feature_columns": self.ensemble.feature_columns,
                "metadata": self.ensemble.metadata,
            }

        # Pre-replay TeamStateTracker ONCE across all historical matches for O(1) per-request predictions
        self._base_tracker = TeamStateTracker()
        for _, row in self.history_df.iterrows():
            self._base_tracker.get_pre_match_features(
                home_team=str(row["HomeTeam"]),
                away_team=str(row["AwayTeam"]),
                match_date=pd.Timestamp(row["Date"]),
                season_id=str(row["season_id"]),
            )
            self._base_tracker.update_post_match(row)

        self.latest_season: str = str(self.history_df["season_id"].iloc[-1])
        self.latest_hist_date: pd.Timestamp = pd.Timestamp(self.history_df["Date"].max())

        self.active_teams: set[str] = set(
            self.history_df.loc[self.history_df["season_id"] == self.latest_season, "HomeTeam"]
        ) | set(
            self.history_df.loc[self.history_df["season_id"] == self.latest_season, "AwayTeam"]
        )
        self.all_teams: set[str] = set(self.history_df["HomeTeam"]) | set(self.history_df["AwayTeam"])
        self.sorted_active_teams: list[str] = sorted(self.active_teams)
        self.sorted_historical_teams: list[str] = sorted(self.all_teams - self.active_teams)

    def _clone_tracker(self) -> TeamStateTracker:
        """Clone pre-replayed tracker dicts so each prediction is isolated and stateless."""
        return copy.deepcopy(self._base_tracker)

    def _build_team_snapshot(
        self,
        tracker: TeamStateTracker,
        team: str,
    ) -> TeamSnapshot:
        s = tracker.get_team_summary(team)
        return TeamSnapshot(
            name=team,
            elo=round(float(s["elo"]), 2),
            points_short=round(float(s["points_short"]), 3),
            points_long=round(float(s["points_long"]), 3),
            goals_for_short=round(float(s["goals_for_short"]), 3),
            goals_ag_short=round(float(s["goals_ag_short"]), 3),
            sot_for_long=round(float(s["sot_for_long"]), 3),
            sot_ag_long=round(float(s["sot_ag_long"]), 3),
            games_played_season=int(round(s["games_played_season"])),
            is_promoted=bool(s["is_promoted"] >= 0.5),
            is_active=team in self.active_teams,
        )

    def get_health(self) -> HealthResponse:
        meta = self.schema_payload.get("metadata", self.ensemble.metadata)
        return HealthResponse(
            status="ok",
            n_matches=int(len(self.history_df)),
            seasons_covered=sorted(self.history_df["season_id"].astype(str).unique().tolist()),
            latest_match_date=str(self.latest_hist_date.date()),
            trained_at_utc=str(meta.get("trained_at_utc", "")),
            active_season=self.latest_season,
            active_team_count=len(self.active_teams),
        )

    def get_teams(self) -> TeamsResponse:
        # Read-only view of base tracker snapshots sorted by Elo descending for quick discovery
        active = [
            self._build_team_snapshot(self._base_tracker, t)
            for t in self.sorted_active_teams
        ]
        historical = [
            self._build_team_snapshot(self._base_tracker, t)
            for t in self.sorted_historical_teams
        ]
        return TeamsResponse(
            active_season=self.latest_season,
            active_teams=active,
            historical_teams=historical,
        )

    def get_benchmarks(self) -> BenchmarksResponse:
        meta = self.schema_payload.get("metadata", self.ensemble.metadata)
        ens_raw = meta.get("walk_forward_aggregate", {})
        market_raw = meta.get("walk_forward_market", {})

        def _to_metric(name: str, m: dict[str, Any]) -> BenchmarkMetrics:
            return BenchmarkMetrics(
                name=name,
                n_matches=int(m.get("n_matches", 0)),
                accuracy=round(float(m.get("accuracy", 0.0)), 6),
                log_loss=round(float(m.get("log_loss", 0.0)), 6),
                rps=round(float(m.get("rps", 0.0)), 6),
                brier=round(float(m.get("brier", 0.0)), 6),
                ece=round(float(m.get("ece", 0.0)), 6),
                mean_pred_draw_prob=round(float(m.get("mean_pred_draw_prob", 0.0)), 6),
                actual_draw_rate=round(float(m.get("actual_draw_rate", 0.0)), 6),
            )

        market_list = [_to_metric(k, v) for k, v in market_raw.items()]
        return BenchmarksResponse(
            trained_at_utc=str(meta.get("trained_at_utc", "")),
            n_train_matches=int(meta.get("n_train_matches", len(self.history_df))),
            seasons_covered=list(meta.get("seasons_covered", [])),
            latest_match_date=str(meta.get("latest_match_date", self.latest_hist_date.date())),
            feature_count=len(self.ensemble.feature_columns),
            blend_weights=BlendWeightsPayload(
                dixon_coles=round(float(self.bundle_weights["dixon_coles"]), 4),
                logistic_regression=round(float(self.bundle_weights["logistic_regression"]), 4),
                xgboost=round(float(self.bundle_weights["xgboost"]), 4),
                temperature=round(self.bundle_temperature, 4),
            ),
            ensemble=_to_metric("Calibrated Ensemble", ens_raw),
            market_benchmarks=market_list,
        )

    def predict(self, req: PredictRequest) -> PredictResponse:
        # Strict allow-list validation against canonical team set
        if req.home_team not in self.all_teams:
            raise ValueError(f"Unknown home_team '{req.home_team}'. Choose a valid club from /api/teams.")
        if req.away_team not in self.all_teams:
            raise ValueError(f"Unknown away_team '{req.away_team}'. Choose a valid club from /api/teams.")

        if req.match_date is not None:
            target_date = pd.Timestamp(req.match_date)
            target_season = get_current_season_code(req.match_date)
        else:
            target_date = pd.Timestamp.today().normalize()
            target_season = self.latest_season
            if target_date > self.latest_hist_date + pd.Timedelta(days=60):
                target_date = self.latest_hist_date + pd.Timedelta(days=7)

        tracker = self._clone_tracker()
        feats = tracker.get_pre_match_features(
            home_team=req.home_team,
            away_team=req.away_team,
            match_date=target_date,
            season_id=target_season,
        )
        feature_df = pd.DataFrame([[feats[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

        raw_forecast = self.ensemble.predict_fixture(
            feature_df=feature_df,
            home_team=req.home_team,
            away_team=req.away_team,
            no_fans=bool(feats["is_behind_closed_doors"] >= 0.5),
        )
        probs = raw_forecast["probs"]
        fair_odds = FairOdds(
            H=round(1.0 / max(probs["H"], 1e-6), 4),
            D=round(1.0 / max(probs["D"], 1e-6), 4),
            A=round(1.0 / max(probs["A"], 1e-6), 4),
        )

        # Compact 6x6 scoreline matrix (0..5 goals each) from Dixon-Coles
        full_mat = self.ensemble.dixon_coles.scoreline_matrix(
            req.home_team,
            req.away_team,
            no_fans=bool(feats["is_behind_closed_doors"] >= 0.5),
        )
        mat_6x6 = np.round(full_mat[:6, :6], 6).tolist()

        comps = raw_forecast["components"]
        forecast_payload = ForecastPayload(
            probs=OutcomeProbs(**probs),
            fair_odds=fair_odds,
            components=ComponentBreakdown(
                dixon_coles=OutcomeProbs(**comps["dixon_coles"]),
                logistic_regression=OutcomeProbs(**comps["logistic_regression"]),
                xgboost=OutcomeProbs(**comps["xgboost"]),
            ),
            expected_home_goals=round(float(raw_forecast["expected_home_goals"]), 4),
            expected_away_goals=round(float(raw_forecast["expected_away_goals"]), 4),
            over_2_5=round(float(raw_forecast["over_2_5"]), 6),
            btts=round(float(raw_forecast["btts"]), 6),
            top_scorelines=[
                ScorelineProb(
                    home_goals=int(s["home_goals"]),
                    away_goals=int(s["away_goals"]),
                    prob=round(float(s["prob"]), 6),
                )
                for s in raw_forecast["top_scorelines"]
            ],
            scoreline_matrix=mat_6x6,
        )

        ev_analysis: EvAnalysis | None = None
        if req.odds is not None:
            odds_dict = {"H": req.odds.H, "D": req.odds.D, "A": req.odds.A}
            ev_rows_raw = compute_ev_report(
                probs=probs,
                odds=odds_dict,
                kelly_fraction=req.kelly_fraction,
                max_stake=MAX_KELLY_STAKE_CAP,
            )
            overround = sum(1.0 / v for v in odds_dict.values()) - 1.0
            ev_rows = [
                EvOutcomeRow(
                    outcome=str(r["outcome"]),  # type: ignore[arg-type]
                    decimal_odds=round(float(r["decimal_odds"]), 4),
                    model_prob=round(float(r["model_prob"]), 6),
                    market_prob=round(float(r["market_prob"]), 6),
                    edge=round(float(r["edge"]), 6),
                    ev=round(float(r["ev"]), 6),
                    suggested_stake=round(float(r["quarter_kelly_stake"]), 6),
                )
                for r in ev_rows_raw
            ]
            best = max(ev_rows, key=lambda r: r.ev)
            has_value = best.ev > req.ev_threshold
            ev_analysis = EvAnalysis(
                ev_threshold=req.ev_threshold,
                kelly_fraction=req.kelly_fraction,
                max_stake_cap=MAX_KELLY_STAKE_CAP,
                overround=round(float(overround), 6),
                rows=ev_rows,
                signal="VALUE" if has_value else "PASS",
                recommended_outcome=best.outcome if has_value else None,
                recommended_ev=best.ev if has_value else None,
                recommended_stake=best.suggested_stake if has_value else None,
            )

        return PredictResponse(
            matchup=MatchupInfo(
                home_team=req.home_team,
                away_team=req.away_team,
                season_id=target_season,
                match_date=str(target_date.date()),
                days_rest_home=float(feats["days_rest_home"]),
                days_rest_away=float(feats["days_rest_away"]),
            ),
            summaries=TeamSummaryPair(
                home=self._build_team_snapshot(tracker, req.home_team),
                away=self._build_team_snapshot(tracker, req.away_team),
            ),
            forecast=forecast_payload,
            ev_analysis=ev_analysis,
        )
