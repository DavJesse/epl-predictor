"""Strict Pydantic v2 request/response schemas for the read-only EPL Predictor API."""

from __future__ import annotations

from datetime import date
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Value must be finite.")
    return value


class HealthResponse(BaseModel):
    """Service, dataset, and model readiness metadata."""

    status: Literal["ok"] = "ok"
    n_matches: int = Field(..., description="Total historical matches loaded in memory.")
    seasons_covered: list[str] = Field(..., description="4-digit season codes loaded (e.g., '2627').")
    latest_match_date: str = Field(..., description="ISO date of the most recent match in the dataset.")
    trained_at_utc: str = Field(..., description="UTC ISO timestamp when the ensemble bundle was trained.")
    active_season: str = Field(..., description="Most recent EPL season code.")
    active_team_count: int = Field(..., description="Number of clubs in the most recent season.")


class TeamSnapshot(BaseModel):
    """Current pre-match strength and form snapshot for a single club."""

    name: str = Field(..., description="Canonical club name matching football-data.co.uk.")
    elo: float = Field(..., description="Current opponent-adjusted Elo rating.")
    points_short: float = Field(..., description="Short-term EWMA points per game (~5 games).")
    points_long: float = Field(..., description="Long-term EWMA points per game (~20 games).")
    goals_for_short: float = Field(..., description="Short-term EWMA goals scored per game.")
    goals_ag_short: float = Field(..., description="Short-term EWMA goals conceded per game.")
    sot_for_long: float = Field(..., description="Long-term EWMA shots on target for per game.")
    sot_ag_long: float = Field(..., description="Long-term EWMA shots on target against per game.")
    games_played_season: int = Field(..., description="Matches played in the latest season.")
    is_promoted: bool = Field(..., description="True if club was newly promoted in the latest season.")
    is_active: bool = Field(..., description="True if club appears in the active/latest season.")


class TeamsResponse(BaseModel):
    """Canonical clubs available for match prediction."""

    active_season: str = Field(..., description="Latest season code.")
    active_teams: list[TeamSnapshot] = Field(..., description="Clubs competing in the latest season.")
    historical_teams: list[TeamSnapshot] = Field(
        ..., description="Other historical clubs present in the multi-season dataset."
    )


class OddsInput(BaseModel):
    """Optional bookmaker decimal odds for Home (H), Draw (D), and Away (A)."""

    model_config = ConfigDict(extra="forbid")

    H: float = Field(..., gt=1.01, le=1000.0, description="Decimal odds for Home Win.", examples=[1.37])
    D: float = Field(..., gt=1.01, le=1000.0, description="Decimal odds for Draw.", examples=[5.60])
    A: float = Field(..., gt=1.01, le=1000.0, description="Decimal odds for Away Win.", examples=[7.60])

    @field_validator("H", "D", "A")
    @classmethod
    def validate_finite_odds(cls, v: float) -> float:
        return _ensure_finite(v)


class PredictRequest(BaseModel):
    """Input payload for forecasting an upcoming EPL match."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "home_team": "Arsenal",
                    "away_team": "Man United",
                    "odds": {"H": 1.37, "D": 5.60, "A": 7.60},
                    "ev_threshold": 0.03,
                    "kelly_fraction": 0.25,
                }
            ]
        },
    )

    home_team: str = Field(..., min_length=1, max_length=64, description="Canonical home club name.")
    away_team: str = Field(..., min_length=1, max_length=64, description="Canonical away club name.")
    match_date: date | None = Field(
        default=None,
        description="Optional ISO fixture date (YYYY-MM-DD). Defaults to current date aligned with dataset.",
    )
    odds: OddsInput | None = Field(
        default=None,
        description="Optional bookmaker decimal odds for Expected Value (EV) & Kelly stake sizing.",
    )
    ev_threshold: float = Field(
        default=0.03,
        ge=0.0,
        le=0.5,
        description="Minimum Expected Value threshold to flag a Value Signal (default 3%).",
    )
    kelly_fraction: float = Field(
        default=0.25,
        gt=0.0,
        le=0.5,
        description="Fractional Kelly multiplier for conservative stake sizing (default 0.25).",
    )

    @field_validator("ev_threshold", "kelly_fraction")
    @classmethod
    def validate_finite_params(cls, v: float) -> float:
        return _ensure_finite(v)

    @model_validator(mode="after")
    def validate_distinct_teams(self) -> "PredictRequest":
        h = self.home_team.strip()
        a = self.away_team.strip()
        if h.lower() == a.lower():
            raise ValueError("home_team and away_team must be different clubs.")
        self.home_team = h
        self.away_team = a
        return self


class OutcomeProbs(BaseModel):
    """Three-way 1X2 outcome probabilities summing to 1.0."""

    H: float = Field(..., ge=0.0, le=1.0, description="Home Win probability.")
    D: float = Field(..., ge=0.0, le=1.0, description="Draw probability.")
    A: float = Field(..., ge=0.0, le=1.0, description="Away Win probability.")


class FairOdds(BaseModel):
    """Model-implied break-even decimal odds (1 / probability)."""

    H: float = Field(..., gt=1.0)
    D: float = Field(..., gt=1.0)
    A: float = Field(..., gt=1.0)


class ComponentBreakdown(BaseModel):
    """Individual base-model 1X2 probabilities before ensembling."""

    dixon_coles: OutcomeProbs
    logistic_regression: OutcomeProbs
    xgboost: OutcomeProbs


class ScorelineProb(BaseModel):
    """Exact full-time scoreline probability from Dixon-Coles."""

    home_goals: int = Field(..., ge=0)
    away_goals: int = Field(..., ge=0)
    prob: float = Field(..., ge=0.0, le=1.0)


class MatchupInfo(BaseModel):
    home_team: str
    away_team: str
    season_id: str
    match_date: str
    days_rest_home: float
    days_rest_away: float


class TeamSummaryPair(BaseModel):
    home: TeamSnapshot
    away: TeamSnapshot


class ForecastPayload(BaseModel):
    """Complete calibrated ensemble + Dixon-Coles match forecast."""

    probs: OutcomeProbs
    fair_odds: FairOdds
    components: ComponentBreakdown
    expected_home_goals: float = Field(..., ge=0.0)
    expected_away_goals: float = Field(..., ge=0.0)
    over_2_5: float = Field(..., ge=0.0, le=1.0)
    btts: float = Field(..., ge=0.0, le=1.0)
    top_scorelines: list[ScorelineProb]
    scoreline_matrix: list[list[float]] = Field(
        ...,
        description="6x6 matrix of exact scoreline probabilities for home goals [0..5] x away goals [0..5].",
    )


class EvOutcomeRow(BaseModel):
    """Per-outcome Expected Value and fractional Kelly stake calculation."""

    outcome: Literal["H", "D", "A"]
    decimal_odds: float
    model_prob: float
    market_prob: float
    edge: float
    ev: float
    suggested_stake: float


class EvAnalysis(BaseModel):
    """Complete EV comparison against user-supplied market odds."""

    ev_threshold: float
    kelly_fraction: float
    max_stake_cap: float
    overround: float = Field(..., description="Bookmaker margin (sum(1/odds) - 1).")
    rows: list[EvOutcomeRow]
    signal: Literal["VALUE", "PASS"]
    recommended_outcome: Literal["H", "D", "A"] | None = None
    recommended_ev: float | None = None
    recommended_stake: float | None = None


class PredictResponse(BaseModel):
    """Full response returned by POST /api/predict."""

    matchup: MatchupInfo
    summaries: TeamSummaryPair
    forecast: ForecastPayload
    ev_analysis: EvAnalysis | None = None


class BenchmarkMetrics(BaseModel):
    """Walk-forward evaluation metrics for a model or bookmaker benchmark."""

    name: str
    n_matches: int
    accuracy: float
    log_loss: float
    rps: float
    brier: float
    ece: float
    mean_pred_draw_prob: float
    actual_draw_rate: float


class BlendWeightsPayload(BaseModel):
    dixon_coles: float
    logistic_regression: float
    xgboost: float
    temperature: float


class BenchmarksResponse(BaseModel):
    """Walk-forward benchmark comparison and model training metadata."""

    trained_at_utc: str
    n_train_matches: int
    seasons_covered: list[str]
    latest_match_date: str
    feature_count: int
    blend_weights: BlendWeightsPayload
    ensemble: BenchmarkMetrics
    market_benchmarks: list[BenchmarkMetrics]


class ErrorResponse(BaseModel):
    """Sanitized error response payload."""

    detail: str
