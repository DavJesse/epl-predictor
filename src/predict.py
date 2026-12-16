"""Live EPL match prediction using the shared leak-free feature pipeline and calibrated ensemble."""

from __future__ import annotations

import difflib
import os
from typing import Any

import pandas as pd

from src.config import ENSEMBLE_BUNDLE_PATH, RAW_DATA_PATH, get_current_season_code
from src.data.loader import load_all_matches
from src.features.build_features import extract_upcoming_match_features
from src.models.train_ensemble import CalibratedEnsemble

TEAM_ALIASES: dict[str, str] = {
    "man utd": "Man United",
    "manchester united": "Man United",
    "man u": "Man United",
    "man city": "Man City",
    "manchester city": "Man City",
    "spurs": "Tottenham",
    "tottenham hotspur": "Tottenham",
    "wolves": "Wolves",
    "wolverhampton": "Wolves",
    "forest": "Nott'm Forest",
    "nottingham forest": "Nott'm Forest",
    "newcastle united": "Newcastle",
    "west ham united": "West Ham",
    "leicester city": "Leicester",
    "leeds united": "Leeds",
    "brighton & hove albion": "Brighton",
    "ipswich town": "Ipswich",
    "luton town": "Luton",
    "norwich city": "Norwich",
    "sheffield utd": "Sheffield United",
}


def resolve_team_name(
    user_input: str,
    available_teams: list[str],
) -> tuple[str | None, list[str]]:
    """Safely resolve a user-supplied team string without silently guessing ambiguous names.

    Returns (resolved_team, candidate_suggestions).
    """
    query = user_input.strip().lower()
    if not query:
        return None, []

    lower_map = {t.lower(): t for t in available_teams}

    # 1. Exact case-insensitive match
    if query in lower_map:
        return lower_map[query], []

    # 2. Known common alias match
    if query in TEAM_ALIASES and TEAM_ALIASES[query] in available_teams:
        return TEAM_ALIASES[query], []

    # 3. Unambiguous substring match (only accept when exactly ONE club matches)
    substring_matches = [t for t in available_teams if query in t.lower()]
    if len(substring_matches) == 1:
        return substring_matches[0], []
    if len(substring_matches) > 1:
        return None, substring_matches

    # 4. Fuzzy typo suggestions (never auto-select silently)
    fuzzy = difflib.get_close_matches(user_input.strip(), available_teams, n=5, cutoff=0.55)
    return None, fuzzy


def compute_ev_report(
    probs: dict[str, float],
    odds: dict[str, float],
    kelly_fraction: float = 0.25,
    max_stake: float = 0.05,
) -> list[dict[str, float | str]]:
    """Compute de-vigged implied probability, Expected Value (EV), and fractional Kelly stake."""
    for key in ("H", "D", "A"):
        if odds[key] <= 1.0:
            raise ValueError(f"Decimal odds for '{key}' must be > 1.0 (got {odds[key]}).")

    inv_sum = sum(1.0 / odds[k] for k in ("H", "D", "A"))
    rows: list[dict[str, float | str]] = []
    for outcome in ("H", "D", "A"):
        p_mod = float(probs[outcome])
        dec = float(odds[outcome])
        p_mkt = (1.0 / dec) / inv_sum
        ev = p_mod * dec - 1.0
        kelly = max(0.0, min(max_stake, kelly_fraction * (ev / (dec - 1.0)))) if ev > 0 else 0.0
        rows.append(
            {
                "outcome": outcome,
                "decimal_odds": dec,
                "model_prob": p_mod,
                "market_prob": p_mkt,
                "edge": p_mod - p_mkt,
                "ev": ev,
                "quarter_kelly_stake": kelly,
            }
        )
    return rows


def predict_match(
    home_team_input: str,
    away_team_input: str,
    odds_home: float | None = None,
    odds_draw: float | None = None,
    odds_away: float | None = None,
    offline: bool = False,
    match_date: str | None = None,
    bundle_path: str = ENSEMBLE_BUNDLE_PATH,
    raw_path: str = RAW_DATA_PATH,
) -> dict[str, Any] | None:
    """Run an end-to-end calibrated forecast for an upcoming EPL fixture."""
    if not os.path.exists(bundle_path):
        print(f"Error: Trained ensemble bundle not found at {bundle_path}. Run `python main.py train` first.")
        return None

    ensemble = CalibratedEnsemble.load(bundle_path=bundle_path)
    history_df = load_all_matches(include_live=not offline, raw_path=raw_path)
    if history_df.empty:
        print("Error: No historical match data available.")
        return None

    # Available teams: prioritize recent seasons so retired clubs don't clutter disambiguation
    latest_season = str(history_df["season_id"].iloc[-1])
    recent_teams = sorted(
        set(history_df.loc[history_df["season_id"] == latest_season, "HomeTeam"])
        | set(history_df.loc[history_df["season_id"] == latest_season, "AwayTeam"])
    )
    all_teams = sorted(set(history_df["HomeTeam"]) | set(history_df["AwayTeam"]))

    home_team, home_cands = resolve_team_name(home_team_input, recent_teams)
    if home_team is None and not home_cands:
        home_team, home_cands = resolve_team_name(home_team_input, all_teams)

    away_team, away_cands = resolve_team_name(away_team_input, recent_teams)
    if away_team is None and not away_cands:
        away_team, away_cands = resolve_team_name(away_team_input, all_teams)

    if not home_team:
        if home_cands:
            print(f"Ambiguous or close match for home team '{home_team_input}'. Did you mean: {', '.join(home_cands)}?")
        else:
            print(f"Could not find home team '{home_team_input}'. Available (season {latest_season}): {', '.join(recent_teams)}")
        return None

    if not away_team:
        if away_cands:
            print(f"Ambiguous or close match for away team '{away_team_input}'. Did you mean: {', '.join(away_cands)}?")
        else:
            print(f"Could not find away team '{away_team_input}'. Available (season {latest_season}): {', '.join(recent_teams)}")
        return None

    if home_team == away_team:
        print(f"Error: Home team and away team cannot be the same club ({home_team}).")
        return None

    # Refresh Dixon-Coles attack/defense ratings if newer live matches exist beyond training cutoff
    latest_hist_date = pd.Timestamp(history_df["Date"].max())
    trained_cutoff = ensemble.metadata.get("latest_match_date")
    if trained_cutoff and latest_hist_date > pd.Timestamp(trained_cutoff):
        ensemble.dixon_coles.fit(history_df, ref_date=latest_hist_date)

    target_date = pd.Timestamp(match_date) if match_date else pd.Timestamp.today().normalize()
    # Keep target season aligned with history when running offline on older cached seasons
    if offline:
        target_season = latest_season
        if target_date > latest_hist_date + pd.Timedelta(days=60):
            target_date = latest_hist_date + pd.Timedelta(days=7)
    else:
        target_season = get_current_season_code(target_date.date())

    feature_row, summaries = extract_upcoming_match_features(
        history_df=history_df,
        home_team=home_team,
        away_team=away_team,
        match_date=target_date,
        season_id=target_season,
    )

    forecast = ensemble.predict_fixture(
        feature_df=feature_row,
        home_team=home_team,
        away_team=away_team,
    )

    h_sum = summaries["home"]
    a_sum = summaries["away"]
    probs = forecast["probs"]

    print(f"\nMatchup: {home_team} (Home) vs {away_team} (Away)  [Season {target_season}]")
    print(
        f"  {home_team:<18} Elo: {h_sum['elo']:6.1f} | Form: {h_sum['points_short']:.2f} pts/g | "
        f"SOT(long): {h_sum['sot_for_long']:.1f}F / {h_sum['sot_ag_long']:.1f}A"
    )
    print(
        f"  {away_team:<18} Elo: {a_sum['elo']:6.1f} | Form: {a_sum['points_short']:.2f} pts/g | "
        f"SOT(long): {a_sum['sot_for_long']:.1f}F / {a_sum['sot_ag_long']:.1f}A"
    )

    print("\nCALIBRATED ENSEMBLE FORECAST")
    print("-" * 46)
    print(f"  {home_team} Win (H):  {probs['H']:6.1%}")
    print(f"  Draw            (D):  {probs['D']:6.1%}")
    print(f"  {away_team} Win (A):  {probs['A']:6.1%}")
    print("-" * 46)
    print(
        f"  Expected Goals:  {home_team} {forecast['expected_home_goals']:.2f} - "
        f"{forecast['expected_away_goals']:.2f} {away_team}"
    )
    print(f"  Over 2.5 Goals:  {forecast['over_2_5']:.1%}  |  BTTS: {forecast['btts']:.1%}")
    top_str = ", ".join(
        f"{s['home_goals']}-{s['away_goals']} ({s['prob']:.1%})"
        for s in forecast["top_scorelines"]
    )
    print(f"  Top Scorelines:  {top_str}")

    ev_rows = None
    if odds_home is not None and odds_draw is not None and odds_away is not None:
        ev_rows = compute_ev_report(probs, {"H": odds_home, "D": odds_draw, "A": odds_away})
        print("\nEXPECTED VALUE (EV) ANALYSIS vs MARKET ODDS")
        print("-" * 68)
        print(f"  {'Outcome':<8} {'Odds':>6} {'Model':>8} {'Market':>8} {'Edge':>8} {'EV':>8} {'1/4 Kelly':>10}")
        for r in ev_rows:
            print(
                f"  {r['outcome']:<8} {r['decimal_odds']:>6.2f} {r['model_prob']:>7.1%} "
                f"{r['market_prob']:>7.1%} {r['edge']:>+7.1%} {r['ev']:>+7.1%} "
                f"{r['quarter_kelly_stake']:>9.2%}"
            )
        best = max(ev_rows, key=lambda x: float(x["ev"]))
        if float(best["ev"]) > 0.03:
            print(
                f"\n  VALUE SIGNAL: '{best['outcome']}' @ {best['decimal_odds']:.2f} "
                f"(EV {best['ev']:+.1%}, suggested 1/4-Kelly: {best['quarter_kelly_stake']:.2%} bankroll)"
            )
        else:
            print("\n  VALUE SIGNAL: No positive-EV edge (>3%) against supplied odds -> Pass.")
    else:
        print("\n  Tip: Supply --odds-home --odds-draw --odds-away for Expected Value (EV) & Kelly sizing.")

    return {
        "home_team": home_team,
        "away_team": away_team,
        "forecast": forecast,
        "summaries": summaries,
        "ev": ev_rows,
    }


def _interactive_cli() -> None:
    print("EPL Match Predictor (Calibrated Dixon-Coles + LogReg + XGBoost Ensemble)")
    home = input("Enter Home Team: ").strip()
    away = input("Enter Away Team: ").strip()
    odds_raw = input("Optional decimal odds 'H D A' (e.g. '1.85 3.60 4.20', or Enter to skip): ").strip()

    oh = od = oa = None
    if odds_raw:
        parts = odds_raw.split()
        if len(parts) == 3:
            try:
                oh, od, oa = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                print("Warning: Could not parse odds; continuing without EV analysis.")
        else:
            print("Warning: Expected 3 space-separated odds values; continuing without EV analysis.")

    predict_match(home, away, odds_home=oh, odds_draw=od, odds_away=oa)


if __name__ == "__main__":
    _interactive_cli()
