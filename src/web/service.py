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
from src.predict import build_multi_market_ev_bundle
from src.web.schemas import (
    BenchmarkMetrics,
    BenchmarksResponse,
    BinaryBenchmarkMetrics,
    BlendWeightsPayload,
    BttsBenchmarks,
    BttsFairOdds,
    BttsMarketForecast,
    BttsProbs,
    ComponentBreakdown,
    EvAnalysis,
    EvOutcomeRow,
    FairOdds,
    ForecastPayload,
    GoalMarketBenchmarks,
    HealthResponse,
    MarketEvAnalysis,
    MarketEvBundle,
    MarketEvRow,
    MatchupInfo,
    OutcomeProbs,
    OverUnderBenchmarks,
    OverUnderFairOdds,
    OverUnderMarketForecast,
    OverUnderProbs,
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
        goal_raw = meta.get("walk_forward_goal_markets")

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

        def _to_binary_metric(name: str, m: dict[str, Any]) -> BinaryBenchmarkMetrics:
            return BinaryBenchmarkMetrics(
                name=name,
                n_matches=int(m.get("n_matches", 0)),
                accuracy=round(float(m.get("accuracy", 0.0)), 6),
                log_loss=round(float(m.get("log_loss", 0.0)), 6),
                brier=round(float(m.get("brier", 0.0)), 6),
                ece=round(float(m.get("ece", 0.0)), 6),
                mean_pred_prob=round(float(m.get("mean_pred_prob", 0.0)), 6),
                actual_rate=round(float(m.get("actual_rate", 0.0)), 6),
            )

        goal_benchmarks: GoalMarketBenchmarks | None = None
        if isinstance(goal_raw, dict) and "over_under_2_5" in goal_raw and "btts" in goal_raw:
            ou_section = goal_raw["over_under_2_5"]
            btts_section = goal_raw["btts"]
            goal_benchmarks = GoalMarketBenchmarks(
                over_under_2_5=OverUnderBenchmarks(
                    dixon_coles=_to_binary_metric("Dixon-Coles Over/Under 2.5", ou_section["dixon_coles"]),
                    market_benchmarks=[
                        _to_binary_metric(k, v)
                        for k, v in ou_section.get("market", {}).items()
                    ],
                ),
                btts=BttsBenchmarks(
                    dixon_coles=_to_binary_metric("Dixon-Coles BTTS", btts_section["dixon_coles"]),
                ),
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
            goal_market_benchmarks=goal_benchmarks,
        )

    @staticmethod
    def _to_market_ev_analysis(raw_m: dict[str, Any] | None) -> MarketEvAnalysis | None:
        if raw_m is None:
            return None
        rows = [
            MarketEvRow(
                outcome=r["outcome"],
                decimal_odds=round(float(r["decimal_odds"]), 4),
                model_prob=round(float(r["model_prob"]), 6),
                market_prob=round(float(r["market_prob"]), 6),
                edge=round(float(r["edge"]), 6),
                ev=round(float(r["ev"]), 6),
                suggested_stake=round(float(r["suggested_stake"]), 6),
                adjusted_stake=round(float(r["adjusted_stake"]), 6),
                loss_prob=round(float(r["loss_prob"]), 6),
                return_std_dev=round(float(r["return_std_dev"]), 6),
                risk_tier=r["risk_tier"],
            )
            for r in raw_m["rows"]
        ]
        return MarketEvAnalysis(
            market=raw_m["market"],
            ev_threshold=float(raw_m["ev_threshold"]),
            kelly_fraction=float(raw_m["kelly_fraction"]),
            max_stake_cap=float(raw_m["max_stake_cap"]),
            overround=round(float(raw_m["overround"]), 6),
            rows=rows,
            signal=raw_m["signal"],
            recommended_outcome=raw_m["recommended_outcome"],
            recommended_ev=round(float(raw_m["recommended_ev"]), 6)
            if raw_m["recommended_ev"] is not None
            else None,
            recommended_stake=round(float(raw_m["recommended_stake"]), 6)
            if raw_m["recommended_stake"] is not None
            else None,
            recommended_adjusted_stake=round(float(raw_m["recommended_adjusted_stake"]), 6)
            if raw_m["recommended_adjusted_stake"] is not None
            else None,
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

        p_over = float(raw_forecast["over_2_5"])
        p_under = max(0.0, min(1.0, 1.0 - p_over))
        p_btts_yes = float(raw_forecast["btts"])
        p_btts_no = max(0.0, min(1.0, 1.0 - p_btts_yes))

        ou_market = OverUnderMarketForecast(
            probs=OverUnderProbs(over=round(p_over, 6), under=round(p_under, 6)),
            fair_odds=OverUnderFairOdds(
                over=round(1.0 / max(p_over, 1e-6), 4),
                under=round(1.0 / max(p_under, 1e-6), 4),
            ),
        )
        btts_market = BttsMarketForecast(
            probs=BttsProbs(yes=round(p_btts_yes, 6), no=round(p_btts_no, 6)),
            fair_odds=BttsFairOdds(
                yes=round(1.0 / max(p_btts_yes, 1e-6), 4),
                no=round(1.0 / max(p_btts_no, 1e-6), 4),
            ),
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
            over_2_5=round(p_over, 6),
            btts=round(p_btts_yes, 6),
            over_under_2_5=ou_market,
            btts_market=btts_market,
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

        # Multi-market EV & risk evaluation
        market_inputs: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
        if req.odds is not None:
            market_inputs["match_result_1x2"] = (
                probs,
                {"H": req.odds.H, "D": req.odds.D, "A": req.odds.A},
            )
        if req.over_under_2_5_odds is not None:
            market_inputs["over_under_2_5"] = (
                {"over": p_over, "under": p_under},
                {"over": req.over_under_2_5_odds.over, "under": req.over_under_2_5_odds.under},
            )
        if req.btts_odds is not None:
            market_inputs["btts"] = (
                {"yes": p_btts_yes, "no": p_btts_no},
                {"yes": req.btts_odds.yes, "no": req.btts_odds.no},
            )

        ev_analysis: EvAnalysis | None = None
        market_ev: MarketEvBundle | None = None

        if market_inputs:
            raw_bundle = build_multi_market_ev_bundle(
                market_inputs=market_inputs,
                ev_threshold=req.ev_threshold,
                kelly_fraction=req.kelly_fraction,
                max_stake=MAX_KELLY_STAKE_CAP,
                total_match_stake_cap=MAX_KELLY_STAKE_CAP,
            )
            m_1x2 = self._to_market_ev_analysis(raw_bundle["match_result_1x2"])
            m_ou = self._to_market_ev_analysis(raw_bundle["over_under_2_5"])
            m_btts = self._to_market_ev_analysis(raw_bundle["btts"])

            market_ev = MarketEvBundle(
                match_result_1x2=m_1x2,
                over_under_2_5=m_ou,
                btts=m_btts,
                total_match_stake_cap=float(raw_bundle["total_match_stake_cap"]),
                combined_raw_stake=round(float(raw_bundle["combined_raw_stake"]), 6),
                combined_capped_stake=round(float(raw_bundle["combined_capped_stake"]), 6),
                recommended_markets=list(raw_bundle["recommended_markets"]),
                correlation_notice=raw_bundle["correlation_notice"],
            )

            # Populate backward-compatible legacy ev_analysis when 1X2 odds were supplied
            if m_1x2 is not None:
                ev_analysis = EvAnalysis(
                    ev_threshold=m_1x2.ev_threshold,
                    kelly_fraction=m_1x2.kelly_fraction,
                    max_stake_cap=m_1x2.max_stake_cap,
                    overround=m_1x2.overround,
                    rows=[
                        EvOutcomeRow(
                            outcome=r.outcome,  # type: ignore[arg-type]
                            decimal_odds=r.decimal_odds,
                            model_prob=r.model_prob,
                            market_prob=r.market_prob,
                            edge=r.edge,
                            ev=r.ev,
                            suggested_stake=r.suggested_stake,
                            adjusted_stake=r.adjusted_stake,
                            loss_prob=r.loss_prob,
                            return_std_dev=r.return_std_dev,
                            risk_tier=r.risk_tier,
                        )
                        for r in m_1x2.rows
                    ],
                    signal=m_1x2.signal,
                    recommended_outcome=m_1x2.recommended_outcome,  # type: ignore[arg-type]
                    recommended_ev=m_1x2.recommended_ev,
                    recommended_stake=m_1x2.recommended_stake,
                    recommended_adjusted_stake=m_1x2.recommended_adjusted_stake,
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
            market_ev=market_ev,
        )
