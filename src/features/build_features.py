"""Leak-free, shared feature engineering pipeline for training and live inference.

Key design guarantees:
1. Strict temporal causality: every match's features are computed strictly from
   pre-match state before updating ratings/EWMAs with that match's outcome.
2. Zero train/serve skew: both batch training (`compute_features`) and single-fixture
   live inference (`extract_upcoming_match_features`) execute the exact same
   `TeamStateTracker` logic.
3. Clean season transitions: inter-season mean regression prevents stale multi-year
   carryover, and newly promoted/returning teams start from realistic promoted priors
   instead of `0/0/0` or multi-year-old relegation stats.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    COVID_NO_FANS_END,
    COVID_NO_FANS_START,
    ELO_HOME_ADV,
    ELO_INITIAL,
    ELO_K,
    ELO_PROMOTED_PRIOR,
    ELO_SEASON_REVERT,
    EWMA_LONG_ALPHA,
    EWMA_SEASON_REVERT,
    EWMA_SHORT_ALPHA,
    EWMA_VENUE_ALPHA,
    FEATURE_COLUMNS,
    LEAGUE_AVG_PRIORS,
    MAX_REST_DAYS,
    PROCESSED_DATA_PATH,
    PROMOTED_TEAM_PRIORS,
    RAW_DATA_PATH,
    get_current_season_code,
)
from src.data.loader import load_raw_data, standardize_matches

_COVID_START_TS = pd.Timestamp(COVID_NO_FANS_START)
_COVID_END_TS = pd.Timestamp(COVID_NO_FANS_END)

_EWMA_KEYS = (
    "goals_for",
    "goals_ag",
    "sot_for",
    "sot_ag",
    "shots_for",
    "shots_ag",
    "corners_for",
    "corners_ag",
    "points",
    "cards",
)

_VENUE_KEYS = ("goals_for", "goals_ag", "sot_for", "sot_ag", "points")


def _safe_float(value: Any, fallback: float) -> float:
    """Return float(value) if finite and non-null, otherwise fallback."""
    if value is None or pd.isna(value):
        return fallback
    val = float(value)
    return val if np.isfinite(val) else fallback


class TeamStateTracker:
    """Chronological state machine tracking leak-free pre-match team ratings and form."""

    def __init__(self) -> None:
        self.current_season: str | None = None
        self.season_index: int = -1
        self.prev_season_teams: set[str] = set()
        self.curr_season_teams: set[str] = set()

        self.elo: dict[str, float] = {}
        self.ewma_short: dict[str, dict[str, float]] = {}
        self.ewma_long: dict[str, dict[str, float]] = {}
        self.ewma_home: dict[str, dict[str, float]] = {}
        self.ewma_away: dict[str, dict[str, float]] = {}

        self.is_promoted: dict[str, float] = {}
        self.games_played_season: dict[str, int] = {}
        self.last_match_date: dict[str, pd.Timestamp | None] = {}

    def _init_team(self, team: str, promoted: bool) -> None:
        """Initialize or reset a team's ratings and EWMAs using appropriate priors."""
        priors = PROMOTED_TEAM_PRIORS if promoted else LEAGUE_AVG_PRIORS
        self.elo[team] = ELO_PROMOTED_PRIOR if promoted else ELO_INITIAL
        self.ewma_short[team] = {k: priors[k] for k in _EWMA_KEYS}
        self.ewma_long[team] = {k: priors[k] for k in _EWMA_KEYS}
        self.ewma_home[team] = {k: priors[k] for k in _VENUE_KEYS}
        self.ewma_away[team] = {k: priors[k] for k in _VENUE_KEYS}
        self.is_promoted[team] = 1.0 if promoted else 0.0
        self.games_played_season[team] = 0
        self.last_match_date[team] = None

    def _advance_season_if_needed(self, season_id: str) -> None:
        """Handle inter-season regression to mean and reset seasonal counters."""
        if self.current_season == season_id:
            return

        if self.current_season is not None:
            self.prev_season_teams = set(self.curr_season_teams)
            # Regress continuing teams' ratings & EWMAs toward league average
            for team in self.prev_season_teams:
                self.elo[team] = (
                    (1.0 - ELO_SEASON_REVERT) * self.elo[team]
                    + ELO_SEASON_REVERT * ELO_INITIAL
                )
                for store, keys in (
                    (self.ewma_short, _EWMA_KEYS),
                    (self.ewma_long, _EWMA_KEYS),
                    (self.ewma_home, _VENUE_KEYS),
                    (self.ewma_away, _VENUE_KEYS),
                ):
                    for k in keys:
                        store[team][k] = (
                            (1.0 - EWMA_SEASON_REVERT) * store[team][k]
                            + EWMA_SEASON_REVERT * LEAGUE_AVG_PRIORS[k]
                        )
                self.is_promoted[team] = 0.0
                self.games_played_season[team] = 0
                self.last_match_date[team] = None

        self.curr_season_teams = set()
        self.current_season = season_id
        self.season_index += 1

    def _ensure_team_ready(self, team: str) -> None:
        """Ensure team exists in current season; re-initialize newly promoted/returning teams."""
        if team in self.curr_season_teams:
            return

        if self.season_index == 0:
            # First season in dataset: no prior season available to distinguish promoted teams
            if team not in self.elo:
                self._init_team(team, promoted=False)
        else:
            if team not in self.prev_season_teams:
                # Newly promoted or returning after relegation: discard stale multi-year state
                self._init_team(team, promoted=True)
            else:
                self.is_promoted[team] = 0.0
                self.games_played_season.setdefault(team, 0)
                self.last_match_date.setdefault(team, None)

        self.curr_season_teams.add(team)

    def _days_rest(self, team: str, match_date: pd.Timestamp) -> float:
        last_dt = self.last_match_date.get(team)
        if last_dt is None or pd.isna(match_date):
            return MAX_REST_DAYS
        delta = (match_date - last_dt).days
        return float(np.clip(delta, 1.0, MAX_REST_DAYS))

    def get_pre_match_features(
        self,
        home_team: str,
        away_team: str,
        match_date: pd.Timestamp,
        season_id: str,
    ) -> dict[str, float]:
        """Extract strictly pre-match feature dict for a fixture without mutating post-match stats."""
        self._advance_season_if_needed(season_id)
        self._ensure_team_ready(home_team)
        self._ensure_team_ready(away_team)

        h_elo = self.elo[home_team]
        a_elo = self.elo[away_team]

        hl = self.ewma_long[home_team]
        al = self.ewma_long[away_team]
        hs = self.ewma_short[home_team]
        as_ = self.ewma_short[away_team]
        hv = self.ewma_home[home_team]
        av = self.ewma_away[away_team]

        rest_h = self._days_rest(home_team, match_date)
        rest_a = self._days_rest(away_team, match_date)

        matchweek = 0.5 * (
            self.games_played_season[home_team] + self.games_played_season[away_team]
        ) + 1.0

        no_fans = (
            1.0
            if (not pd.isna(match_date) and _COVID_START_TS <= match_date <= _COVID_END_TS)
            else 0.0
        )

        return {
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": h_elo - a_elo,
            "home_sot_for_long": hl["sot_for"],
            "home_sot_ag_long": hl["sot_ag"],
            "away_sot_for_long": al["sot_for"],
            "away_sot_ag_long": al["sot_ag"],
            "sot_diff_long": (hl["sot_for"] - hl["sot_ag"]) - (al["sot_for"] - al["sot_ag"]),
            "shots_diff_long": (hl["shots_for"] - hl["shots_ag"]) - (al["shots_for"] - al["shots_ag"]),
            "gd_diff_long": (hl["goals_for"] - hl["goals_ag"]) - (al["goals_for"] - al["goals_ag"]),
            "points_diff_long": hl["points"] - al["points"],
            "corners_diff_long": (hl["corners_for"] - hl["corners_ag"]) - (al["corners_for"] - al["corners_ag"]),
            "cards_diff_long": hl["cards"] - al["cards"],
            "points_diff_short": hs["points"] - as_["points"],
            "gd_diff_short": (hs["goals_for"] - hs["goals_ag"]) - (as_["goals_for"] - as_["goals_ag"]),
            "sot_diff_short": (hs["sot_for"] - hs["sot_ag"]) - (as_["sot_for"] - as_["sot_ag"]),
            "venue_points_diff": hv["points"] - av["points"],
            "venue_gd_diff": (hv["goals_for"] - hv["goals_ag"]) - (av["goals_for"] - av["goals_ag"]),
            "venue_sot_diff": (hv["sot_for"] - hv["sot_ag"]) - (av["sot_for"] - av["sot_ag"]),
            "days_rest_home": rest_h,
            "days_rest_away": rest_a,
            "rest_diff": rest_h - rest_a,
            "home_is_promoted": self.is_promoted[home_team],
            "away_is_promoted": self.is_promoted[away_team],
            "matchweek": float(matchweek),
            "is_behind_closed_doors": no_fans,
        }

    def update_post_match(self, row: pd.Series) -> None:
        """Update ratings, EWMAs, and counters after a completed match."""
        ht = str(row["HomeTeam"])
        at = str(row["AwayTeam"])
        match_date = pd.Timestamp(row["Date"])
        fthg = float(row["FTHG"])
        ftag = float(row["FTAG"])
        ftr = str(row["FTR"])

        # 1. Update Elo with home-advantage offset and log goal-margin multiplier
        eh = self.elo[ht]
        ea = self.elo[at]
        no_fans = _COVID_START_TS <= match_date <= _COVID_END_TS
        effective_home_adv = 0.0 if no_fans else ELO_HOME_ADV

        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + effective_home_adv)) / 400.0))
        act_h = 1.0 if ftr == "H" else (0.5 if ftr == "D" else 0.0)
        gd_mult = float(np.log(abs(fthg - ftag) + 1.0) + 1.0)
        delta = ELO_K * gd_mult * (act_h - exp_h)

        self.elo[ht] = eh + delta
        self.elo[at] = ea - delta

        # 2. Extract match stats with fallback to current long EWMA if an individual stat is missing
        hl = self.ewma_long[ht]
        al = self.ewma_long[at]

        h_pts = 3.0 if ftr == "H" else (1.0 if ftr == "D" else 0.0)
        a_pts = 3.0 if ftr == "A" else (1.0 if ftr == "D" else 0.0)

        hst = _safe_float(row.get("HST"), hl["sot_for"])
        ast = _safe_float(row.get("AST"), al["sot_for"])
        hs_val = _safe_float(row.get("HS"), hl["shots_for"])
        as_val = _safe_float(row.get("AS"), al["shots_for"])
        hc = _safe_float(row.get("HC"), hl["corners_for"])
        ac = _safe_float(row.get("AC"), al["corners_for"])
        hy = _safe_float(row.get("HY"), 1.7)
        ay = _safe_float(row.get("AY"), 1.7)
        hr = _safe_float(row.get("HR"), 0.0)
        ar = _safe_float(row.get("AR"), 0.0)

        h_obs = {
            "goals_for": fthg,
            "goals_ag": ftag,
            "sot_for": hst,
            "sot_ag": ast,
            "shots_for": hs_val,
            "shots_ag": as_val,
            "corners_for": hc,
            "corners_ag": ac,
            "points": h_pts,
            "cards": hy + 2.0 * hr,
        }
        a_obs = {
            "goals_for": ftag,
            "goals_ag": fthg,
            "sot_for": ast,
            "sot_ag": hst,
            "shots_for": as_val,
            "shots_ag": hs_val,
            "corners_for": ac,
            "corners_ag": hc,
            "points": a_pts,
            "cards": ay + 2.0 * ar,
        }

        for k in _EWMA_KEYS:
            self.ewma_short[ht][k] = (
                EWMA_SHORT_ALPHA * h_obs[k] + (1.0 - EWMA_SHORT_ALPHA) * self.ewma_short[ht][k]
            )
            self.ewma_long[ht][k] = (
                EWMA_LONG_ALPHA * h_obs[k] + (1.0 - EWMA_LONG_ALPHA) * self.ewma_long[ht][k]
            )
            self.ewma_short[at][k] = (
                EWMA_SHORT_ALPHA * a_obs[k] + (1.0 - EWMA_SHORT_ALPHA) * self.ewma_short[at][k]
            )
            self.ewma_long[at][k] = (
                EWMA_LONG_ALPHA * a_obs[k] + (1.0 - EWMA_LONG_ALPHA) * self.ewma_long[at][k]
            )

        for k in _VENUE_KEYS:
            self.ewma_home[ht][k] = (
                EWMA_VENUE_ALPHA * h_obs[k] + (1.0 - EWMA_VENUE_ALPHA) * self.ewma_home[ht][k]
            )
            self.ewma_away[at][k] = (
                EWMA_VENUE_ALPHA * a_obs[k] + (1.0 - EWMA_VENUE_ALPHA) * self.ewma_away[at][k]
            )

        self.games_played_season[ht] += 1
        self.games_played_season[at] += 1
        self.last_match_date[ht] = match_date
        self.last_match_date[at] = match_date

    def get_team_summary(self, team: str) -> dict[str, float]:
        """Return a readable snapshot of a team's current pre-match ratings & EWMA form."""
        return {
            "elo": self.elo[team],
            "points_short": self.ewma_short[team]["points"],
            "points_long": self.ewma_long[team]["points"],
            "goals_for_short": self.ewma_short[team]["goals_for"],
            "goals_ag_short": self.ewma_short[team]["goals_ag"],
            "sot_for_long": self.ewma_long[team]["sot_for"],
            "sot_ag_long": self.ewma_long[team]["sot_ag"],
            "games_played_season": float(self.games_played_season[team]),
            "is_promoted": self.is_promoted[team],
        }


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free pre-match features for all historical matches in chronological order."""
    clean_df = standardize_matches(df)
    tracker = TeamStateTracker()
    rows: list[dict[str, float | int]] = []

    for _, row in clean_df.iterrows():
        feats = tracker.get_pre_match_features(
            home_team=str(row["HomeTeam"]),
            away_team=str(row["AwayTeam"]),
            match_date=pd.Timestamp(row["Date"]),
            season_id=str(row["season_id"]),
        )
        feats["match_id"] = int(row["match_id"])
        rows.append(feats)
        tracker.update_post_match(row)

    feat_df = pd.DataFrame(rows)
    # Drop any stale feature columns before merging to make compute_features idempotent
    existing_overlap = [c for c in FEATURE_COLUMNS if c in clean_df.columns]
    if existing_overlap:
        clean_df = clean_df.drop(columns=existing_overlap)

    merged = clean_df.merge(feat_df, on="match_id", how="left", validate="one_to_one")
    return merged


def extract_upcoming_match_features(
    history_df: pd.DataFrame,
    home_team: str,
    away_team: str,
    match_date: pd.Timestamp | None = None,
    season_id: str | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Replay historical matches and extract the exact pre-match feature vector for a live fixture.

    Guarantees exact parity with `compute_features`.
    """
    clean_df = standardize_matches(history_df)
    tracker = TeamStateTracker()

    for _, row in clean_df.iterrows():
        tracker.get_pre_match_features(
            home_team=str(row["HomeTeam"]),
            away_team=str(row["AwayTeam"]),
            match_date=pd.Timestamp(row["Date"]),
            season_id=str(row["season_id"]),
        )
        tracker.update_post_match(row)

    target_date = pd.Timestamp(match_date) if match_date is not None else pd.Timestamp.today().normalize()
    target_season = season_id or get_current_season_code(target_date.date())

    feats = tracker.get_pre_match_features(
        home_team=home_team,
        away_team=away_team,
        match_date=target_date,
        season_id=target_season,
    )
    feature_row = pd.DataFrame([[feats[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    summaries = {
        "home": tracker.get_team_summary(home_team),
        "away": tracker.get_team_summary(away_team),
    }
    return feature_row, summaries


def build_and_save_features(
    raw_path: str = RAW_DATA_PATH,
    processed_path: str = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Load raw data, engineer all leak-free features, and save processed dataset."""
    print(f"Loading raw match history from {raw_path}...")
    raw_df = load_raw_data(raw_path)
    print(f"Computing leak-free features for {len(raw_df)} matches across {raw_df['season_id'].nunique()} seasons...")
    processed = compute_features(raw_df)

    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    processed.to_csv(processed_path, index=False)
    print(f"Saved processed dataset ({processed.shape[0]} rows, {len(FEATURE_COLUMNS)} model features) to {processed_path}")
    return processed


if __name__ == "__main__":
    build_and_save_features()
