"""Strict Pydantic v2 request/response schemas for the read-only EPL Predictor API."""

from __future__ import annotations

from datetime import date
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RiskTier = Literal["LOW", "MODERATE", "HIGH"]
MarketKey = Literal["match_result_1x2", "over_under_2_5", "btts"]
AnyOutcome = Literal["H", "D", "A", "over", "under", "yes", "no"]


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


class OverUnderOddsInput(BaseModel):
    """Optional two-sided bookmaker decimal odds for Over / Under 2.5 Goals."""

    model_config = ConfigDict(extra="forbid")

    over: float = Field(..., gt=1.01, le=1000.0, description="Decimal odds for Over 2.5 Goals.", examples=[1.72])
    under: float = Field(..., gt=1.01, le=1000.0, description="Decimal odds for Under 2.5 Goals.", examples=[2.15])

    @field_validator("over", "under")
    @classmethod
    def validate_finite_odds(cls, v: float) -> float:
        return _ensure_finite(v)


class BttsOddsInput(BaseModel):
    """Optional two-sided bookmaker decimal odds for Both Teams To Score (BTTS)."""

    model_config = ConfigDict(extra="forbid")

    yes: float = Field(..., gt=1.01, le=1000.0, description="Decimal odds for BTTS Yes.", examples=[2.05])
    no: float = Field(..., gt=1.01, le=1000.0, description="Decimal odds for BTTS No.", examples=[1.78])

    @field_validator("yes", "no")
    @classmethod
    def validate_finite_odds(cls, v: float) -> float:
        return _ensure_finite(v)


class PredictRequest(BaseModel):
    """Input payload for forecasting an upcoming EPL match across 1X2, O/U 2.5, and BTTS."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "home_team": "Arsenal",
                    "away_team": "Man United",
                    "odds": {"H": 1.37, "D": 5.60, "A": 7.60},
                    "over_under_2_5_odds": {"over": 1.72, "under": 2.15},
                    "btts_odds": {"yes": 2.05, "no": 1.78},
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
        description="Optional 3-way bookmaker decimal odds (H, D, A) for Match Result EV & Kelly sizing.",
    )
    over_under_2_5_odds: OverUnderOddsInput | None = Field(
        default=None,
        description="Optional 2-way bookmaker decimal odds (over, under) for Over/Under 2.5 Goals EV & risk sizing.",
    )
    btts_odds: BttsOddsInput | None = Field(
        default=None,
        description="Optional 2-way bookmaker decimal odds (yes, no) for Both Teams To Score EV & risk sizing.",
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


class OverUnderProbs(BaseModel):
    over: float = Field(..., ge=0.0, le=1.0)
    under: float = Field(..., ge=0.0, le=1.0)


class OverUnderFairOdds(BaseModel):
    over: float = Field(..., gt=1.0)
    under: float = Field(..., gt=1.0)


class OverUnderMarketForecast(BaseModel):
    """Dixon-Coles Over/Under 2.5 Goals probabilities and break-even fair odds."""

    probs: OverUnderProbs
    fair_odds: OverUnderFairOdds


class BttsProbs(BaseModel):
    yes: float = Field(..., ge=0.0, le=1.0)
    no: float = Field(..., ge=0.0, le=1.0)


class BttsFairOdds(BaseModel):
    yes: float = Field(..., gt=1.0)
    no: float = Field(..., gt=1.0)


class BttsMarketForecast(BaseModel):
    """Dixon-Coles Both Teams To Score (BTTS) probabilities and break-even fair odds."""

    probs: BttsProbs
    fair_odds: BttsFairOdds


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
    over_under_2_5: OverUnderMarketForecast
    btts_market: BttsMarketForecast
    top_scorelines: list[ScorelineProb]
    scoreline_matrix: list[list[float]] = Field(
        ...,
        description="6x6 matrix of exact scoreline probabilities for home goals [0..5] x away goals [0..5].",
    )


class EvOutcomeRow(BaseModel):
    """Per-outcome 1X2 Expected Value, risk metrics, and fractional Kelly stake."""

    outcome: Literal["H", "D", "A"]
    decimal_odds: float
    model_prob: float
    market_prob: float
    edge: float
    ev: float
    suggested_stake: float
    adjusted_stake: float
    loss_prob: float
    return_std_dev: float
    risk_tier: RiskTier


class EvAnalysis(BaseModel):
    """Backward-compatible 1X2 EV comparison against user-supplied market odds."""

    ev_threshold: float
    kelly_fraction: float
    max_stake_cap: float
    overround: float = Field(..., description="Bookmaker margin (sum(1/odds) - 1).")
    rows: list[EvOutcomeRow]
    signal: Literal["VALUE", "PASS"]
    recommended_outcome: Literal["H", "D", "A"] | None = None
    recommended_ev: float | None = None
    recommended_stake: float | None = None
    recommended_adjusted_stake: float | None = None


class MarketEvRow(BaseModel):
    """Generalized per-option EV, risk, and stake row across 1X2, O/U 2.5, and BTTS."""

    outcome: AnyOutcome
    decimal_odds: float
    model_prob: float
    market_prob: float
    edge: float
    ev: float
    suggested_stake: float
    adjusted_stake: float
    loss_prob: float = Field(..., ge=0.0, le=1.0, description="Probability that a stake on this option loses.")
    return_std_dev: float = Field(..., ge=0.0, description="1-unit stake return standard deviation.")
    risk_tier: RiskTier = Field(..., description="Volatility tier: LOW (>=55%), MODERATE (35-55%), HIGH (<35%).")


class MarketEvAnalysis(BaseModel):
    """Complete EV and risk breakdown for a single market (1X2, Over/Under 2.5, or BTTS)."""

    market: MarketKey
    ev_threshold: float
    kelly_fraction: float
    max_stake_cap: float
    overround: float = Field(..., description="Bookmaker margin (sum(1/odds) - 1).")
    rows: list[MarketEvRow]
    signal: Literal["VALUE", "PASS"]
    recommended_outcome: AnyOutcome | None = None
    recommended_ev: float | None = None
    recommended_stake: float | None = None
    recommended_adjusted_stake: float | None = None


class MarketEvBundle(BaseModel):
    """Multi-market EV & risk container with 5% combined same-match exposure capping."""

    match_result_1x2: MarketEvAnalysis | None = None
    over_under_2_5: MarketEvAnalysis | None = None
    btts: MarketEvAnalysis | None = None
    total_match_stake_cap: float = Field(..., description="Maximum combined bankroll stake allowed on one fixture.")
    combined_raw_stake: float = Field(..., description="Sum of recommended stakes before single-match capping.")
    combined_capped_stake: float = Field(..., description="Sum of adjusted stakes after single-match capping.")
    recommended_markets: list[MarketKey] = Field(..., description="Markets clearing ev_threshold.")
    correlation_notice: str | None = Field(
        default=None,
        description="Advisory notice emitted when >=2 correlated markets on the same match show positive EV.",
    )


class PredictResponse(BaseModel):
    """Full response returned by POST /api/predict."""

    matchup: MatchupInfo
    summaries: TeamSummaryPair
    forecast: ForecastPayload
    ev_analysis: EvAnalysis | None = None
    market_ev: MarketEvBundle | None = None


class BenchmarkMetrics(BaseModel):
    """Walk-forward evaluation metrics for a 3-way 1X2 model or bookmaker benchmark."""

    name: str
    n_matches: int
    accuracy: float
    log_loss: float
    rps: float
    brier: float
    ece: float
    mean_pred_draw_prob: float
    actual_draw_rate: float


class BinaryBenchmarkMetrics(BaseModel):
    """Walk-forward binary calibration metrics for Over/Under 2.5 or BTTS."""

    name: str
    n_matches: int
    accuracy: float
    log_loss: float
    brier: float
    ece: float
    mean_pred_prob: float
    actual_rate: float


class OverUnderBenchmarks(BaseModel):
    dixon_coles: BinaryBenchmarkMetrics
    market_benchmarks: list[BinaryBenchmarkMetrics]


class BttsBenchmarks(BaseModel):
    dixon_coles: BinaryBenchmarkMetrics


class GoalMarketBenchmarks(BaseModel):
    over_under_2_5: OverUnderBenchmarks
    btts: BttsBenchmarks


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
    goal_market_benchmarks: GoalMarketBenchmarks | None = None


class BookmakerSummary(BaseModel):
    """Identifier and display title for an available bookmaker firm."""

    key: str = Field(..., description="Machine-readable bookmaker key (e.g., 'betway', 'market_average').")
    title: str = Field(..., description="Human-readable bookmaker name (e.g., 'Betway').")


class BookmakerOddsEntry(BaseModel):
    """Decimal odds offered by a single bookmaker (or synthesized market average) for one fixture."""

    key: str = Field(..., description="Bookmaker key (e.g., 'betway', 'bet365', 'market_average').")
    title: str = Field(..., description="Bookmaker display title.")
    last_update: str | None = Field(default=None, description="UTC ISO timestamp of last bookmaker update.")
    odds_1x2: OddsInput | None = Field(default=None, description="3-way Match Result (1X2) decimal odds.")
    over_under_2_5_odds: OverUnderOddsInput | None = Field(
        default=None, description="2-way Over/Under 2.5 Goals decimal odds (strictly line 2.5)."
    )


class UpcomingFixture(BaseModel):
    """A scheduled upcoming EPL match with canonical club names and per-bookmaker odds."""

    id: str = Field(..., description="Upstream fixture identifier.")
    commence_time: str = Field(..., description="Scheduled kickoff timestamp in UTC ISO-8601 format.")
    match_date: str = Field(..., description="Fixture date in YYYY-MM-DD format for prediction requests.")
    home_team: str = Field(..., description="Canonical home club name matching the ML model.")
    away_team: str = Field(..., description="Canonical away club name matching the ML model.")
    bookmakers: list[BookmakerOddsEntry] = Field(
        ..., description="Available bookmaker odds (Market Average first, then individual firms)."
    )


class UpcomingFixturesResponse(BaseModel):
    """Response returned by GET /api/upcoming-fixtures."""

    available: bool = Field(..., description="True when live upcoming fixtures were loaded successfully.")
    message: str | None = Field(default=None, description="Status or fallback notice for the user.")
    cached_at_utc: str | None = Field(default=None, description="UTC ISO timestamp when odds were cached.")
    cache_ttl_seconds: int = Field(..., description="Server-side cache TTL in seconds.")
    fixtures: list[UpcomingFixture] = Field(default_factory=list, description="Chronologically sorted upcoming matches.")
    available_bookmakers: list[BookmakerSummary] = Field(
        default_factory=list, description="Distinct bookmakers available across returned fixtures."
    )


class ErrorResponse(BaseModel):
    """Sanitized error response payload."""

    detail: str
