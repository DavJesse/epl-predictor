"""Central configuration for the EPL Match Predictor pipeline."""

from __future__ import annotations

from datetime import date
import os
import re

# Project directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
SEASONS_CACHE_DIR = os.path.join(RAW_DATA_DIR, "seasons")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models_registry")

# Data & artifact paths
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, "epl_history_raw.csv")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "epl_training_data.csv")
ENSEMBLE_BUNDLE_PATH = os.path.join(MODELS_DIR, "ensemble_bundle.json")
XGB_MODEL_PATH = os.path.join(MODELS_DIR, "outcome_model_xgb.json")
RF_MODEL_PATH = os.path.join(MODELS_DIR, "outcome_model_rf.joblib")
FEATURE_SCHEMA_PATH = os.path.join(MODELS_DIR, "feature_schema.json")

# Data source settings (HTTPS-only, strict season validation)
FOOTBALL_DATA_BASE_URL = "https://www.football-data.co.uk/mmz4281"
SEASON_CODE_PATTERN = re.compile(r"^\d{4}$")
HTTP_TIMEOUT_SECONDS = 15
MAX_CSV_BYTES = 10 * 1024 * 1024  # 10 MB safety limit

# Expanded historical seasons (2014/15 through 2025/26)
HISTORICAL_SEASONS: list[str] = [
    "1415",
    "1516",
    "1617",
    "1718",
    "1819",
    "1920",
    "2021",
    "2122",
    "2223",
    "2324",
    "2425",
    "2526",
]


def get_current_season_code(today: date | None = None) -> str:
    """Return the football-data.co.uk 4-digit EPL season code for a given date.

    EPL seasons run August through May:
      - Aug-Dec of year Y -> YY(Y+1) (e.g., Dec 2026 -> '2627')
      - Jan-Jul of year Y -> (Y-1)YY (e.g., Mar 2026 -> '2526')
    """
    ref = today or date.today()
    start_year = ref.year if ref.month >= 8 else ref.year - 1
    end_year = start_year + 1
    return f"{start_year % 100:02d}{end_year % 100:02d}"


# Canonical ordinal class ordering (Away < Draw < Home) — required for RPS
CLASS_LABELS: list[str] = ["A", "D", "H"]
LABEL_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(CLASS_LABELS)}
IDX_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(CLASS_LABELS)}
TARGET_COLUMN = "FTR"

# Core match schema
CORE_REQUIRED_COLUMNS: list[str] = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
]
MATCH_STAT_COLUMNS: list[str] = [
    "HS",
    "AS",
    "HST",
    "AST",
    "HC",
    "AC",
    "HY",
    "AY",
    "HR",
    "AR",
]

# COVID-19 behind-closed-doors window in the EPL (Project Restart + 2020/21)
COVID_NO_FANS_START = "2020-06-17"
COVID_NO_FANS_END = "2021-05-17"

# Running Elo rating hyperparameters
ELO_INITIAL = 1500.0
ELO_PROMOTED_PRIOR = 1400.0
ELO_K = 20.0
ELO_HOME_ADV = 60.0
ELO_SEASON_REVERT = 0.25

# Exponentially Weighted Moving Average (EWMA) hyperparameters
EWMA_SHORT_ALPHA = 0.25   # ~5-game responsive form window
EWMA_LONG_ALPHA = 0.08    # ~20-25 game true underlying team quality
EWMA_VENUE_ALPHA = 0.15   # Venue-specific (Home-only / Away-only) form
EWMA_SEASON_REVERT = 0.35  # Inter-season shrinkage toward league average
MAX_REST_DAYS = 14.0      # Cap rest days to avoid summer-break outliers

# Realistic league-average priors (used for cold-start / season-break regression)
LEAGUE_AVG_PRIORS: dict[str, float] = {
    "goals_for": 1.40,
    "goals_ag": 1.40,
    "sot_for": 4.40,
    "sot_ag": 4.40,
    "shots_for": 12.80,
    "shots_ag": 12.80,
    "corners_for": 5.20,
    "corners_ag": 5.20,
    "points": 1.37,
    "cards": 1.90,
}

# Newly promoted teams start modestly below league average rather than at 0/0/0
PROMOTED_TEAM_PRIORS: dict[str, float] = {
    "goals_for": 1.05,
    "goals_ag": 1.65,
    "sot_for": 3.50,
    "sot_ag": 5.10,
    "shots_for": 10.50,
    "shots_ag": 14.50,
    "corners_for": 4.40,
    "corners_ag": 5.90,
    "points": 0.95,
    "cards": 2.00,
}

# Canonical pre-match feature list (strictly zero odds, strictly leak-free)
FEATURE_COLUMNS: list[str] = [
    # Opponent-adjusted strength (Elo)
    "home_elo",
    "away_elo",
    "elo_diff",
    # Long-term underlying quality (EWMA long)
    "home_sot_for_long",
    "home_sot_ag_long",
    "away_sot_for_long",
    "away_sot_ag_long",
    "sot_diff_long",
    "shots_diff_long",
    "gd_diff_long",
    "points_diff_long",
    "corners_diff_long",
    "cards_diff_long",
    # Short-term form (EWMA short)
    "points_diff_short",
    "gd_diff_short",
    "sot_diff_short",
    # Venue-specific splits (Home team at home vs Away team away)
    "venue_points_diff",
    "venue_gd_diff",
    "venue_sot_diff",
    # Schedule & context
    "days_rest_home",
    "days_rest_away",
    "rest_diff",
    "home_is_promoted",
    "away_is_promoted",
    "matchweek",
    "is_behind_closed_doors",
]

# Training & calibration defaults
TIME_DECAY_HALF_LIFE_DAYS = 730.0  # ~2 seasons half-life for sample weighting
COVID_SAMPLE_WEIGHT_MULT = 0.50    # Downweight behind-closed-doors season
RANDOM_SEED = 42
