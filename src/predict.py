"""Live EPL match prediction using the shared leak-free feature pipeline and calibrated ensemble."""

from __future__ import annotations

import difflib
import math
import os
from typing import Any, Literal, Sequence

import pandas as pd

from src.config import ENSEMBLE_BUNDLE_PATH, RAW_DATA_PATH, get_current_season_code
from src.data.loader import load_all_matches
from src.features.build_features import extract_upcoming_match_features
from src.models.train_ensemble import CalibratedEnsemble

RiskTier = Literal["LOW", "MODERATE", "HIGH"]

MARKET_OUTCOMES: dict[str, tuple[str, ...]] = {
    "match_result_1x2": ("H", "D", "A"),
    "over_under_2_5": ("over", "under"),
    "btts": ("yes", "no"),
}

MARKET_LABELS: dict[str, str] = {
    "match_result_1x2": "Match Result (1X2)",
    "over_under_2_5": "Over / Under 2.5 Goals",
    "btts": "Both Teams To Score (BTTS)",
}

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


def classify_risk_tier(model_prob: float) -> RiskTier:
    """Classify per-option payout volatility tier from model win probability."""
    if model_prob >= 0.55:
        return "LOW"
    if model_prob >= 0.35:
        return "MODERATE"
    return "HIGH"


def compute_market_ev_report(
    probs: dict[str, float],
    odds: dict[str, float],
    outcomes: Sequence[str],
    kelly_fraction: float = 0.25,
    max_stake: float = 0.05,
) -> dict[str, Any]:
    """Compute de-vigged implied probs, EV, fractional Kelly stake, and risk metrics for any N-way market."""
    for key in outcomes:
        if key not in odds:
            raise ValueError(f"Missing decimal odds for outcome '{key}'.")
        if key not in probs:
            raise ValueError(f"Missing model probability for outcome '{key}'.")
        dec_val = float(odds[key])
        if not math.isfinite(dec_val) or dec_val <= 1.0:
            raise ValueError(f"Decimal odds for '{key}' must be finite and > 1.0 (got {odds[key]}).")

    inv_sum = sum(1.0 / float(odds[k]) for k in outcomes)
    overround = inv_sum - 1.0
    rows: list[dict[str, Any]] = []

    for outcome in outcomes:
        p_mod = float(probs[outcome])
        dec = float(odds[outcome])
        p_mkt = (1.0 / dec) / inv_sum
        edge = p_mod - p_mkt
        ev = p_mod * dec - 1.0
        kelly = max(0.0, min(max_stake, kelly_fraction * (ev / (dec - 1.0)))) if ev > 0 else 0.0
        loss_prob = max(0.0, min(1.0, 1.0 - p_mod))
        return_std_dev = dec * math.sqrt(max(p_mod * (1.0 - p_mod), 0.0))
        risk_tier = classify_risk_tier(p_mod)

        rows.append(
            {
                "outcome": outcome,
                "decimal_odds": dec,
                "model_prob": p_mod,
                "market_prob": p_mkt,
                "edge": edge,
                "ev": ev,
                "suggested_stake": kelly,
                "adjusted_stake": kelly,
                "quarter_kelly_stake": kelly,
                "loss_prob": loss_prob,
                "return_std_dev": return_std_dev,
                "risk_tier": risk_tier,
            }
        )

    return {
        "overround": overround,
        "rows": rows,
    }


def compute_ev_report(
    probs: dict[str, float],
    odds: dict[str, float],
    kelly_fraction: float = 0.25,
    max_stake: float = 0.05,
) -> list[dict[str, Any]]:
    """Backward-compatible 1X2 (H/D/A) EV, Kelly, and risk report."""
    report = compute_market_ev_report(
        probs=probs,
        odds=odds,
        outcomes=MARKET_OUTCOMES["match_result_1x2"],
        kelly_fraction=kelly_fraction,
        max_stake=max_stake,
    )
    return report["rows"]


def build_multi_market_ev_bundle(
    market_inputs: dict[str, tuple[dict[str, float], dict[str, float]]],
    ev_threshold: float = 0.03,
    kelly_fraction: float = 0.25,
    max_stake: float = 0.05,
    total_match_stake_cap: float = 0.05,
) -> dict[str, Any]:
    """Evaluate EV, risk metrics, and 5%-capped combined exposure across 1X2, O/U 2.5, and BTTS."""
    evaluated: dict[str, dict[str, Any] | None] = {
        "match_result_1x2": None,
        "over_under_2_5": None,
        "btts": None,
    }
    recommended_markets: list[str] = []

    for market_key in ("match_result_1x2", "over_under_2_5", "btts"):
        if market_key not in market_inputs:
            continue
        probs_dict, odds_dict = market_inputs[market_key]
        outcomes = MARKET_OUTCOMES[market_key]
        rep = compute_market_ev_report(
            probs=probs_dict,
            odds=odds_dict,
            outcomes=outcomes,
            kelly_fraction=kelly_fraction,
            max_stake=max_stake,
        )
        rows = rep["rows"]
        best = max(rows, key=lambda r: float(r["ev"]))
        has_value = float(best["ev"]) > ev_threshold

        if has_value:
            recommended_markets.append(market_key)

        evaluated[market_key] = {
            "market": market_key,
            "ev_threshold": float(ev_threshold),
            "kelly_fraction": float(kelly_fraction),
            "max_stake_cap": float(max_stake),
            "overround": float(rep["overround"]),
            "rows": rows,
            "signal": "VALUE" if has_value else "PASS",
            "recommended_outcome": str(best["outcome"]) if has_value else None,
            "recommended_ev": float(best["ev"]) if has_value else None,
            "recommended_stake": float(best["suggested_stake"]) if has_value else None,
            "recommended_adjusted_stake": float(best["suggested_stake"]) if has_value else None,
        }

    # Apply same-match combined exposure cap (default 5%) proportionally across recommended markets
    combined_raw_stake = sum(
        float(evaluated[m]["recommended_stake"] or 0.0)  # type: ignore[index]
        for m in recommended_markets
    )

    if combined_raw_stake > total_match_stake_cap and combined_raw_stake > 0.0:
        scale = total_match_stake_cap / combined_raw_stake
        for m in recommended_markets:
            m_data = evaluated[m]
            assert m_data is not None
            rec_out = m_data["recommended_outcome"]
            m_data["recommended_adjusted_stake"] = float(m_data["recommended_stake"]) * scale
            for row in m_data["rows"]:
                if row["outcome"] == rec_out:
                    row["adjusted_stake"] = float(row["suggested_stake"]) * scale
        combined_capped_stake = float(total_match_stake_cap)
    else:
        combined_capped_stake = float(combined_raw_stake)

    correlation_notice: str | None = None
    if len(recommended_markets) >= 2:
        cap_pct = total_match_stake_cap * 100.0
        correlation_notice = (
            f"Multiple markets on this fixture show positive EV ({', '.join(recommended_markets)}). "
            f"Same-match 1X2, Over/Under 2.5, and BTTS outcomes are statistically correlated; "
            f"combined exposure is capped at {cap_pct:.1f}% of bankroll."
        )

    return {
        "match_result_1x2": evaluated["match_result_1x2"],
        "over_under_2_5": evaluated["over_under_2_5"],
        "btts": evaluated["btts"],
        "total_match_stake_cap": float(total_match_stake_cap),
        "combined_raw_stake": float(combined_raw_stake),
        "combined_capped_stake": float(combined_capped_stake),
        "recommended_markets": recommended_markets,
        "correlation_notice": correlation_notice,
    }


def _print_market_ev_table(title: str, m_data: dict[str, Any]) -> None:
    print(f"\nEXPECTED VALUE & RISK — {title} (Vig: {m_data['overround']:.2%})")
    print("-" * 86)
    print(
        f"  {'Outcome':<8} {'Odds':>6} {'Model':>7} {'Market':>7} "
        f"{'Edge':>7} {'EV':>7} {'StdDev':>7} {'Risk':>8} {'Stake':>8}"
    )
    for r in m_data["rows"]:
        stake_val = float(r["adjusted_stake"])
        print(
            f"  {r['outcome']:<8} {r['decimal_odds']:>6.2f} {r['model_prob']:>6.1%} "
            f"{r['market_prob']:>6.1%} {r['edge']:>+6.1%} {r['ev']:>+6.1%} "
            f"{r['return_std_dev']:>7.2f} {r['risk_tier']:>8} {stake_val:>7.2%}"
        )
    if m_data["signal"] == "VALUE" and m_data["recommended_outcome"]:
        rec_out = m_data["recommended_outcome"]
        rec_row = next(r for r in m_data["rows"] if r["outcome"] == rec_out)
        print(
            f"  VALUE SIGNAL: '{rec_out}' @ {rec_row['decimal_odds']:.2f} "
            f"(EV {m_data['recommended_ev']:+.1%}, Risk: {rec_row['risk_tier']}, "
            f"Stake: {m_data['recommended_adjusted_stake']:.2%} bankroll)"
        )
    else:
        print(f"  VALUE SIGNAL: PASS (no edge > {m_data['ev_threshold']:.1%} EV)")


def predict_match(
    home_team_input: str,
    away_team_input: str,
    odds_home: float | None = None,
    odds_draw: float | None = None,
    odds_away: float | None = None,
    odds_over: float | None = None,
    odds_under: float | None = None,
    odds_btts_yes: float | None = None,
    odds_btts_no: float | None = None,
    offline: bool = False,
    match_date: str | None = None,
    bundle_path: str = ENSEMBLE_BUNDLE_PATH,
    raw_path: str = RAW_DATA_PATH,
) -> dict[str, Any] | None:
    """Run an end-to-end calibrated forecast for an upcoming EPL fixture across 1X2, O/U 2.5, and BTTS."""
    # Validate complete market odds pairs before loading artifacts
    any_1x2 = any(x is not None for x in (odds_home, odds_draw, odds_away))
    all_1x2 = all(x is not None for x in (odds_home, odds_draw, odds_away))
    if any_1x2 and not all_1x2:
        print("Error: 1X2 odds require all three values (--odds-home, --odds-draw, --odds-away).")
        return None

    any_ou = (odds_over is not None) or (odds_under is not None)
    all_ou = (odds_over is not None) and (odds_under is not None)
    if any_ou and not all_ou:
        print("Error: Over/Under 2.5 odds require both sides (--odds-over and --odds-under).")
        return None

    any_btts = (odds_btts_yes is not None) or (odds_btts_no is not None)
    all_btts = (odds_btts_yes is not None) and (odds_btts_no is not None)
    if any_btts and not all_btts:
        print("Error: BTTS odds require both sides (--odds-btts-yes and --odds-btts-no).")
        return None

    if not os.path.exists(bundle_path):
        print(f"Error: Trained ensemble bundle not found at {bundle_path}. Run `python main.py train` first.")
        return None

    ensemble = CalibratedEnsemble.load(bundle_path=bundle_path)
    history_df = load_all_matches(include_live=not offline, raw_path=raw_path)
    if history_df.empty:
        print("Error: No historical match data available.")
        return None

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

    latest_hist_date = pd.Timestamp(history_df["Date"].max())
    trained_cutoff = ensemble.metadata.get("latest_match_date")
    if trained_cutoff and latest_hist_date > pd.Timestamp(trained_cutoff):
        ensemble.dixon_coles.fit(history_df, ref_date=latest_hist_date)

    target_date = pd.Timestamp(match_date) if match_date else pd.Timestamp.today().normalize()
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
    ou_probs = {"over": float(forecast["over_2_5"]), "under": float(1.0 - forecast["over_2_5"])}
    btts_probs = {"yes": float(forecast["btts"]), "no": float(1.0 - forecast["btts"])}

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
    print("-" * 52)
    print(f"  {home_team} Win (H):  {probs['H']:6.1%}   (Fair: {1.0 / max(probs['H'], 1e-6):.2f})")
    print(f"  Draw            (D):  {probs['D']:6.1%}   (Fair: {1.0 / max(probs['D'], 1e-6):.2f})")
    print(f"  {away_team} Win (A):  {probs['A']:6.1%}   (Fair: {1.0 / max(probs['A'], 1e-6):.2f})")
    print("-" * 52)
    print(
        f"  Expected Goals:  {home_team} {forecast['expected_home_goals']:.2f} - "
        f"{forecast['expected_away_goals']:.2f} {away_team}"
    )
    print(
        f"  Over 2.5 Goals:  {ou_probs['over']:.1%} (Fair {1.0 / max(ou_probs['over'], 1e-6):.2f})  |  "
        f"Under 2.5: {ou_probs['under']:.1%} (Fair {1.0 / max(ou_probs['under'], 1e-6):.2f})"
    )
    print(
        f"  BTTS Yes:        {btts_probs['yes']:.1%} (Fair {1.0 / max(btts_probs['yes'], 1e-6):.2f})  |  "
        f"BTTS No:   {btts_probs['no']:.1%} (Fair {1.0 / max(btts_probs['no'], 1e-6):.2f})"
    )
    top_str = ", ".join(
        f"{s['home_goals']}-{s['away_goals']} ({s['prob']:.1%})"
        for s in forecast["top_scorelines"]
    )
    print(f"  Top Scorelines:  {top_str}")

    market_inputs: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
    if all_1x2:
        market_inputs["match_result_1x2"] = (
            probs,
            {"H": float(odds_home), "D": float(odds_draw), "A": float(odds_away)},  # type: ignore[arg-type]
        )
    if all_ou:
        market_inputs["over_under_2_5"] = (
            ou_probs,
            {"over": float(odds_over), "under": float(odds_under)},  # type: ignore[arg-type]
        )
    if all_btts:
        market_inputs["btts"] = (
            btts_probs,
            {"yes": float(odds_btts_yes), "no": float(odds_btts_no)},  # type: ignore[arg-type]
        )

    market_ev: dict[str, Any] | None = None
    ev_rows: list[dict[str, Any]] | None = None
    if market_inputs:
        market_ev = build_multi_market_ev_bundle(market_inputs)
        if market_ev["match_result_1x2"] is not None:
            ev_rows = market_ev["match_result_1x2"]["rows"]
        for m_key in ("match_result_1x2", "over_under_2_5", "btts"):
            if market_ev[m_key] is not None:
                _print_market_ev_table(MARKET_LABELS[m_key], market_ev[m_key])
        if market_ev["correlation_notice"]:
            print(
                f"\n  SAME-MATCH EXPOSURE CAP ({market_ev['total_match_stake_cap']:.1%}): "
                f"raw={market_ev['combined_raw_stake']:.2%} -> capped={market_ev['combined_capped_stake']:.2%}"
            )
            print(f"  NOTE: {market_ev['correlation_notice']}")
    else:
        print(
            "\n  Tip: Supply --odds-home/--odds-draw/--odds-away, "
            "--odds-over/--odds-under, or --odds-btts-yes/--odds-btts-no for EV & risk sizing."
        )

    return {
        "home_team": home_team,
        "away_team": away_team,
        "forecast": forecast,
        "summaries": summaries,
        "ev": ev_rows,
        "market_ev": market_ev,
    }


def _interactive_cli() -> None:
    print("EPL Match Predictor (Calibrated Dixon-Coles + LogReg + XGBoost Ensemble)")
    home = input("Enter Home Team: ").strip()
    away = input("Enter Away Team: ").strip()
    odds_raw = input("Optional 1X2 odds 'H D A' (or Enter to skip): ").strip()
    ou_raw = input("Optional Over/Under 2.5 odds 'Over Under' (or Enter to skip): ").strip()
    btts_raw = input("Optional BTTS odds 'Yes No' (or Enter to skip): ").strip()

    oh = od = oa = oo = ou = by = bn = None
    if odds_raw:
        parts = odds_raw.split()
        if len(parts) == 3:
            try:
                oh, od, oa = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                print("Warning: Could not parse 1X2 odds; skipping.")
    if ou_raw:
        parts = ou_raw.split()
        if len(parts) == 2:
            try:
                oo, ou = float(parts[0]), float(parts[1])
            except ValueError:
                print("Warning: Could not parse Over/Under 2.5 odds; skipping.")
    if btts_raw:
        parts = btts_raw.split()
        if len(parts) == 2:
            try:
                by, bn = float(parts[0]), float(parts[1])
            except ValueError:
                print("Warning: Could not parse BTTS odds; skipping.")

    predict_match(
        home,
        away,
        odds_home=oh,
        odds_draw=od,
        odds_away=oa,
        odds_over=oo,
        odds_under=ou,
        odds_btts_yes=by,
        odds_btts_no=bn,
    )


if __name__ == "__main__":
    _interactive_cli()
