"""Comprehensive unit and integrity test suite for the EPL Match Predictor pipeline."""

from __future__ import annotations

from datetime import date
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

import main as cli_main
from src.config import (
    COVID_SAMPLE_WEIGHT_MULT,
    ELO_PROMOTED_PRIOR,
    FEATURE_COLUMNS,
    MAX_CSV_BYTES,
    MAX_REST_DAYS,
    PROMOTED_TEAM_PRIORS,
    get_current_season_code,
)
from src.data.loader import (
    _fetch_csv_from_url,
    _validate_season_code,
    download_data,
    standardize_matches,
)
from src.features.build_features import compute_features, extract_upcoming_match_features
from src.models.dixon_coles import DixonColesModel, _tau_matrix
from src.models.evaluate import (
    compute_sample_weights,
    devig_binary_odds,
    devig_odds,
    encode_targets,
    evaluate_binary_predictions,
    expected_calibration_error,
    multiclass_brier_score,
    ranked_probability_score,
    simulate_ev_betting,
    walk_forward_season_splits,
)
from src.models.train_ensemble import (
    CalibratedEnsemble,
    JsonLogisticModel,
    _load_clean_training_df,
    blend_and_calibrate,
    fit_regularized_xgb,
    optimize_blend_and_temperature,
)
from src.predict import (
    build_multi_market_ev_bundle,
    classify_risk_tier,
    compute_ev_report,
    compute_market_ev_report,
    predict_match,
    resolve_team_name,
)


def _make_synthetic_matches() -> pd.DataFrame:
    """Create a small multi-season synthetic EPL dataset covering all scorelines & transitions."""
    rows = [
        # Season 1920
        {"Date": "10/08/2019", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 2, "FTAG": 1, "FTR": "H", "HS": 14, "AS": 10, "HST": 6, "AST": 3, "HC": 7, "AC": 4, "HY": 1, "AY": 2, "HR": 0, "AR": 0, "season_id": "1920", "PSA": 3.5, "PSD": 3.4, "PSH": 2.1},
        {"Date": "17/08/2019", "HomeTeam": "Chelsea", "AwayTeam": "Burnley", "FTHG": 3, "FTAG": 0, "FTR": "H", "HS": 18, "AS": 6, "HST": 8, "AST": 1, "HC": 9, "AC": 2, "HY": 1, "AY": 3, "HR": 0, "AR": 0, "season_id": "1920", "PSA": 6.5, "PSD": 4.2, "PSH": 1.5},
        {"Date": "24/08/2019", "HomeTeam": "Burnley", "AwayTeam": "Arsenal", "FTHG": 1, "FTAG": 1, "FTR": "D", "HS": 9, "AS": 15, "HST": 3, "AST": 5, "HC": 4, "AC": 8, "HY": 2, "AY": 1, "HR": 0, "AR": 0, "season_id": "1920", "PSA": 1.7, "PSD": 3.8, "PSH": 5.0},
        # Season 2021 (inside COVID no-fans window; Burnley absent / relegated; Leeds promoted)
        {"Date": "12/09/2020", "HomeTeam": "Arsenal", "AwayTeam": "Leeds", "FTHG": 2, "FTAG": 0, "FTR": "H", "HS": 15, "AS": 9, "HST": 6, "AST": 2, "HC": 6, "AC": 5, "HY": 1, "AY": 2, "HR": 0, "AR": 0, "season_id": "2021", "PSA": 5.5, "PSD": 4.0, "PSH": 1.6},
        {"Date": "19/09/2020", "HomeTeam": "Leeds", "AwayTeam": "Chelsea", "FTHG": 0, "FTAG": 1, "FTR": "A", "HS": 10, "AS": 14, "HST": 3, "AST": 6, "HC": 4, "AC": 7, "HY": 2, "AY": 1, "HR": 0, "AR": 0, "season_id": "2021", "PSA": 1.8, "PSD": 3.7, "PSH": 4.4},
        {"Date": "26/09/2020", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTHG": 0, "FTAG": 0, "FTR": "D", "HS": 11, "AS": 11, "HST": 3, "AST": 3, "HC": 5, "AC": 5, "HY": 2, "AY": 2, "HR": 0, "AR": 0, "season_id": "2021", "PSA": 2.8, "PSD": 3.3, "PSH": 2.6},
        # Season 2122 (Burnley returns after 1 season away — must NOT inherit stale 1920 stats!)
        {"Date": "14/08/2021", "HomeTeam": "Burnley", "AwayTeam": "Arsenal", "FTHG": 1, "FTAG": 0, "FTR": "H", "HS": 8, "AS": 13, "HST": 2, "AST": 5, "HC": 3, "AC": 6, "HY": 2, "AY": 1, "HR": 0, "AR": 0, "season_id": "2122", "PSA": 1.9, "PSD": 3.6, "PSH": 4.2},
        {"Date": "21/08/2021", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 0, "FTAG": 2, "FTR": "A", "HS": 10, "AS": 16, "HST": 3, "AST": 7, "HC": 4, "AC": 8, "HY": 1, "AY": 1, "HR": 0, "AR": 0, "season_id": "2122", "PSA": 2.3, "PSD": 3.4, "PSH": 3.1},
    ]
    return pd.DataFrame(rows)


class TestConfigAndDataLoader(unittest.TestCase):
    def test_current_season_code_boundaries(self) -> None:
        self.assertEqual(get_current_season_code(date(2026, 7, 31)), "2526")
        self.assertEqual(get_current_season_code(date(2026, 8, 1)), "2627")
        self.assertEqual(get_current_season_code(date(2026, 12, 31)), "2627")
        self.assertEqual(get_current_season_code(date(2027, 1, 1)), "2627")

    def test_validate_season_code_rejects_invalid_and_traversal_inputs(self) -> None:
        self.assertEqual(_validate_season_code("2324"), "2324")
        for bad in ("../etc", "23245", "23", "abcd", "", "23/24"):
            with self.assertRaises(ValueError):
                _validate_season_code(bad)

    def test_fetch_csv_security_guards(self) -> None:
        # Reject non-HTTPS URLs before making any network call
        with self.assertRaises(ValueError):
            _fetch_csv_from_url("http://www.football-data.co.uk/mmz4281/2324/E0.csv")

        # Enforce MAX_CSV_BYTES limit on streaming downloads
        oversized_resp = MagicMock()
        oversized_resp.raise_for_status.return_value = None
        oversized_resp.iter_content.return_value = [b"x" * (MAX_CSV_BYTES + 1)]
        with patch("src.data.loader.requests.get", return_value=oversized_resp):
            with self.assertRaises(ValueError):
                _fetch_csv_from_url("https://www.football-data.co.uk/mmz4281/2324/E0.csv")

    def test_standardize_matches_handles_mixed_dates_duplicates_and_malformed_rows(self) -> None:
        raw = pd.DataFrame(
            [
                # Mixed dd/mm/yy and dd/mm/yyyy, no Time column
                {"Date": "18/08/18", "HomeTeam": " Arsenal ", "AwayTeam": "Chelsea", "FTHG": 2, "FTAG": 1, "FTR": "H", "season_id": 1819.0},
                # Duplicate of same fixture with updated score (keep='last' should retain 3-1)
                {"Date": "18/08/2018", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 3, "FTAG": 1, "FTR": "H", "season_id": "1819"},
                # Earlier fixture placed later in input to verify chronological sorting
                {"Date": "11/08/2018", "HomeTeam": "Burnley", "AwayTeam": "Arsenal", "FTHG": 0, "FTAG": 2, "FTR": "A", "season_id": "1819"},
                # Unplayed fixture (NaN score) -> dropped
                {"Date": "25/08/2018", "HomeTeam": "Chelsea", "AwayTeam": "Burnley", "FTHG": np.nan, "FTAG": np.nan, "FTR": np.nan, "season_id": "1819"},
                # Corrupted FTR -> dropped
                {"Date": "26/08/2018", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTHG": 1, "FTAG": 1, "FTR": "INVALID", "season_id": "1819"},
            ]
        )
        clean = standardize_matches(raw)
        self.assertEqual(len(clean), 2)
        self.assertEqual(clean["match_id"].tolist(), [0, 1])
        self.assertEqual(clean.iloc[0]["HomeTeam"], "Burnley")
        self.assertEqual(clean.iloc[1]["HomeTeam"], "Arsenal")
        self.assertEqual(clean.iloc[1]["FTHG"], 3)
        self.assertEqual(clean.iloc[1]["season_id"], "1819")
        self.assertIn("Time", clean.columns)

        # Missing required core column raises ValueError
        with self.assertRaises(ValueError):
            standardize_matches(pd.DataFrame({"Date": ["10/08/2019"], "HomeTeam": ["Arsenal"]}))

    def test_download_data_offline_cache_fallback(self) -> None:
        sample = _make_synthetic_matches().iloc[:3].copy()
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "raw.csv")
            cache_dir = os.path.join(tmpdir, "seasons")
            os.makedirs(cache_dir, exist_ok=True)
            sample.to_csv(os.path.join(cache_dir, "E0_1920.csv"), index=False)

            with (
                patch("src.data.loader.SEASONS_CACHE_DIR", cache_dir),
                patch("src.data.loader.RAW_DATA_DIR", tmpdir),
                patch("src.data.loader.download_season", side_effect=ConnectionError("offline")),
            ):
                loaded = download_data(seasons=["1920"], include_live=False, save_path=save_path)
                self.assertEqual(len(loaded), 3)
                self.assertTrue(os.path.exists(save_path))


class TestFeatureEngineering(unittest.TestCase):
    def test_zero_future_leakage(self) -> None:
        """Mutating outcomes of match t must NOT change any feature of match <= t."""
        df_orig = _make_synthetic_matches()
        df_mut = df_orig.copy()
        # Mutate match index 2 (Burnley vs Arsenal on 24/08/2019) drastically
        df_mut.loc[2, "FTHG"] = 9
        df_mut.loc[2, "FTAG"] = 0
        df_mut.loc[2, "FTR"] = "H"
        df_mut.loc[2, "HST"] = 20

        f_orig = compute_features(df_orig)
        f_mut = compute_features(df_mut)

        # Matches 0, 1, 2 (up to and including mutated match) must have identical pre-match features
        np.testing.assert_allclose(
            f_orig.loc[:2, FEATURE_COLUMNS].to_numpy(dtype=float),
            f_mut.loc[:2, FEATURE_COLUMNS].to_numpy(dtype=float),
            atol=1e-12,
        )
        # Match 3 (Arsenal's next game) MUST change because Arsenal played in match 2
        self.assertFalse(
            np.allclose(
                f_orig.loc[3, FEATURE_COLUMNS].to_numpy(dtype=float),
                f_mut.loc[3, FEATURE_COLUMNS].to_numpy(dtype=float),
                atol=1e-9,
            )
        )

    def test_promoted_and_returning_teams_have_no_stale_carryover(self) -> None:
        """Newly promoted and returning relegated clubs must start at promoted priors, not 0 or stale form."""
        feats = compute_features(_make_synthetic_matches())
        self.assertFalse(feats[FEATURE_COLUMNS].isna().any().any())

        # Leeds on debut in 2021 (row 3, away) must be marked promoted with ELO_PROMOTED_PRIOR
        row_leeds = feats.iloc[3]
        self.assertEqual(row_leeds["away_is_promoted"], 1.0)
        self.assertAlmostEqual(row_leeds["away_elo"], ELO_PROMOTED_PRIOR, places=6)
        self.assertAlmostEqual(row_leeds["away_sot_for_long"], PROMOTED_TEAM_PRIORS["sot_for"], places=6)

        # Burnley returning in 2122 after being absent in 2021 (row 6, home) must reset to promoted prior
        row_burnley = feats.iloc[6]
        self.assertEqual(row_burnley["home_is_promoted"], 1.0)
        self.assertAlmostEqual(row_burnley["home_elo"], ELO_PROMOTED_PRIOR, places=6)

    def test_train_serve_parity(self) -> None:
        """extract_upcoming_match_features must match compute_features bit-for-bit on held-out match."""
        df = standardize_matches(_make_synthetic_matches())
        batch = compute_features(df)

        for k in [1, 3, 6, 7]:
            history = df.iloc[:k].copy()
            target_row = df.iloc[k]
            live_X, _ = extract_upcoming_match_features(
                history_df=history,
                home_team=str(target_row["HomeTeam"]),
                away_team=str(target_row["AwayTeam"]),
                match_date=pd.Timestamp(target_row["Date"]),
                season_id=str(target_row["season_id"]),
            )
            batch_vec = batch.loc[k, FEATURE_COLUMNS].to_numpy(dtype=float)
            live_vec = live_X[FEATURE_COLUMNS].to_numpy(dtype=float)[0]
            np.testing.assert_allclose(live_vec, batch_vec, atol=1e-12)

    def test_missing_match_stats_do_not_propagate_nans(self) -> None:
        """Missing HST/HS/HC/HY/HR in a single match must fall back cleanly without creating NaNs."""
        df = _make_synthetic_matches()
        for col in ("HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"):
            df.loc[1, col] = np.nan
        feats = compute_features(df)
        self.assertFalse(feats[FEATURE_COLUMNS].isna().any().any())
        self.assertTrue(np.all(np.isfinite(feats[FEATURE_COLUMNS].to_numpy(dtype=float))))

    def test_covid_window_flag_and_home_advantage_adjustment(self) -> None:
        """COVID no-fans window sets flag=1.0 and removes home_adv bonus from Elo expectation."""
        df = _make_synthetic_matches()
        feats = compute_features(df)
        # Rows 0-2 are Aug 2019 (fans present), rows 3-5 are Sep 2020 (no fans), rows 6-7 are Aug 2021 (fans present)
        self.assertEqual(feats.loc[0, "is_behind_closed_doors"], 0.0)
        self.assertEqual(feats.loc[3, "is_behind_closed_doors"], 1.0)
        self.assertEqual(feats.loc[6, "is_behind_closed_doors"], 0.0)

        # Identical home win by equal teams should award MORE Elo during no-fans (lower expected home prob)
        def _elo_gain_for_date(match_date_str: str) -> float:
            pair = pd.DataFrame(
                [
                    {"Date": match_date_str, "HomeTeam": "TeamA", "AwayTeam": "TeamB", "FTHG": 1, "FTAG": 0, "FTR": "H", "season_id": "2021"},
                    {"Date": "30/05/2021", "HomeTeam": "TeamA", "AwayTeam": "TeamB", "FTHG": 0, "FTAG": 0, "FTR": "D", "season_id": "2021"},
                ]
            )
            f = compute_features(pair)
            return float(f.loc[1, "home_elo"] - f.loc[0, "home_elo"])

        gain_covid = _elo_gain_for_date("10/10/2020")
        gain_normal = _elo_gain_for_date("20/05/2021")
        self.assertGreater(gain_covid, gain_normal)

    def test_rest_days_clamping_and_compute_features_idempotency(self) -> None:
        """Rest days clamp to [1, MAX_REST_DAYS], and compute_features is idempotent."""
        df = _make_synthetic_matches()
        first = compute_features(df)
        second = compute_features(first)

        np.testing.assert_allclose(
            first[FEATURE_COLUMNS].to_numpy(dtype=float),
            second[FEATURE_COLUMNS].to_numpy(dtype=float),
            atol=1e-12,
        )
        # Opening match of season always gets MAX_REST_DAYS
        self.assertEqual(first.loc[0, "days_rest_home"], MAX_REST_DAYS)
        self.assertEqual(first.loc[3, "days_rest_home"], MAX_REST_DAYS)
        # Subsequent match 7 days later gets 7.0 days rest
        self.assertEqual(first.loc[4, "days_rest_home"], 7.0)
        self.assertTrue((first["days_rest_home"] >= 1.0).all())
        self.assertTrue((first["days_rest_home"] <= MAX_REST_DAYS).all())

    def test_gameweek_1_cold_start_newly_promoted_club_live_inference(self) -> None:
        """Live inference for a brand-new promoted club with 0 matches in the new season must succeed cleanly."""
        hist = standardize_matches(_make_synthetic_matches())
        live_X, summaries = extract_upcoming_match_features(
            history_df=hist,
            home_team="Ipswich",
            away_team="Arsenal",
            match_date=pd.Timestamp("2022-08-06"),
            season_id="2223",
        )
        self.assertEqual(list(live_X.columns), FEATURE_COLUMNS)
        self.assertFalse(live_X.isna().any().any())
        self.assertEqual(live_X.iloc[0]["home_is_promoted"], 1.0)
        self.assertAlmostEqual(live_X.iloc[0]["home_elo"], ELO_PROMOTED_PRIOR, places=6)
        self.assertEqual(summaries["home"]["games_played_season"], 0.0)


class TestEvaluationAndMetrics(unittest.TestCase):
    def test_rps_respects_ordinal_distance(self) -> None:
        """Predicting Draw when Away occurs must score better (lower RPS) than predicting Home."""
        y = np.array([0])  # Away win
        p_draw = np.array([[0.05, 0.90, 0.05]])
        p_home = np.array([[0.05, 0.05, 0.90]])
        self.assertLess(ranked_probability_score(y, p_draw), ranked_probability_score(y, p_home))

    def test_brier_and_devig_math(self) -> None:
        y = encode_targets(["A", "D", "H"])
        perfect = np.eye(3)
        self.assertAlmostEqual(multiclass_brier_score(y, perfect), 0.0, places=8)
        self.assertAlmostEqual(ranked_probability_score(y, perfect), 0.0, places=8)

        df = pd.DataFrame({"PSA": [2.0, np.nan], "PSD": [3.0, 3.0], "PSH": [4.0, 2.0]})
        probs, mask = devig_odds(df, cols=("PSA", "PSD", "PSH"))
        self.assertEqual(mask.tolist(), [True, False])
        self.assertAlmostEqual(float(probs[0].sum()), 1.0, places=9)
        self.assertGreater(probs[0, 0], probs[0, 2])

    def test_expected_calibration_error_bounds(self) -> None:
        # Perfectly calibrated constant forecast matching true frequencies -> ECE == 0
        y = np.array([0, 1, 2, 2])
        p_cal = np.tile([0.25, 0.25, 0.50], (4, 1))
        self.assertAlmostEqual(expected_calibration_error(y, p_cal), 0.0, places=8)

        # Confidently wrong predictions -> high ECE
        p_wrong = np.tile([0.98, 0.01, 0.01], (4, 1))
        self.assertGreater(expected_calibration_error(y, p_wrong), 0.35)

    def test_walk_forward_splits_strictly_chronological(self) -> None:
        df = _make_synthetic_matches()
        splits = walk_forward_season_splits(df, min_train_seasons=1)
        self.assertEqual([s for s, _, _ in splits], ["2021", "2122"])
        for test_season, tr_idx, te_idx in splits:
            self.assertTrue((df.loc[tr_idx, "season_id"] < test_season).all())
            self.assertTrue((df.loc[te_idx, "season_id"] == test_season).all())

    def test_compute_sample_weights_recency_and_covid_downweight(self) -> None:
        df = pd.DataFrame(
            {
                "Date": ["2019-08-10", "2020-10-10", "2021-10-10"],
            }
        )
        w = compute_sample_weights(df, ref_date=pd.Timestamp("2022-01-01"), half_life_days=365.0)
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=9)
        # Most recent normal match must outweigh older normal match
        self.assertGreater(w[2], w[0])
        # COVID match (2020-10-10) must be downweighted relative to pure recency decay
        w_no_covid_pen = compute_sample_weights(
            df, ref_date=pd.Timestamp("2022-01-01"), half_life_days=365.0, covid_mult=1.0
        )
        self.assertAlmostEqual(
            (w[1] / w[2]) / (w_no_covid_pen[1] / w_no_covid_pen[2]),
            COVID_SAMPLE_WEIGHT_MULT,
            places=6,
        )

    def test_simulate_ev_betting_threshold_and_kelly_cap(self) -> None:
        df = pd.DataFrame(
            {
                "FTR": ["H", "A", "D"],
                "AvgA": [5.0, 2.0, 3.0],
                "AvgD": [4.0, 3.5, 3.0],
                "AvgH": [2.0, 3.0, 3.0],
            }
        )
        # Match 0: H has EV = 0.70*2.0 - 1 = +0.40 (wins! +1.0u)
        # Match 1: A has EV = 0.45*2.0 - 1 = -0.10, all <= 0 (no bet)
        # Match 2: D has EV = 0.34*3.0 - 1 = +0.02 <= 0.05 threshold (no bet)
        probs = np.array(
            [
                [0.10, 0.20, 0.70],
                [0.45, 0.25, 0.30],
                [0.33, 0.34, 0.33],
            ]
        )
        sim = simulate_ev_betting(df, probs, ev_threshold=0.05, kelly_fraction=0.25, max_stake=0.05)
        self.assertEqual(sim["bets"], 1)
        self.assertEqual(sim["wins"], 1)
        self.assertAlmostEqual(sim["flat_profit"], 1.0, places=6)
        # Full Kelly = 0.40 / (2.0 - 1) = 0.40; 1/4 Kelly = 0.10 -> capped at max_stake = 0.05
        # Winning at 2.0 odds multiplies bankroll by 1 + 0.05 * (2.0 - 1.0) = 1.05
        self.assertAlmostEqual(sim["kelly_final_bankroll"], 1.05, places=6)


class TestDixonColesAndEnsemble(unittest.TestCase):
    def test_dixon_coles_analytical_gradient_matches_numerical_optimum(self) -> None:
        """Verify analytical-gradient MLE matches independent numerical-gradient MLE across all tau branches."""
        df = standardize_matches(_make_synthetic_matches())
        dc = DixonColesModel(xi=0.001, l2_reg=0.1).fit(df)

        # Independently compute the penalized NLL without analytical gradients and verify optimality
        teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
        t2i = {t: i for i, t in enumerate(teams)}
        n_teams = len(teams)
        h_idx = df["HomeTeam"].map(t2i).to_numpy(dtype=int)
        a_idx = df["AwayTeam"].map(t2i).to_numpy(dtype=int)
        hg = df["FTHG"].to_numpy(dtype=int)
        ag = df["FTAG"].to_numpy(dtype=int)
        dates = pd.to_datetime(df["Date"])
        age = np.maximum((dates.max() - dates).dt.days.to_numpy(dtype=float), 0.0)
        w = np.exp(-0.001 * age)
        w = w / np.mean(w)
        has_fans = (~((dates >= pd.Timestamp("2020-06-17")) & (dates <= pd.Timestamp("2021-05-17")))).to_numpy(dtype=float)
        log_fact = gammaln(hg + 1.0) + gammaln(ag + 1.0)

        def nll_only(params: np.ndarray) -> float:
            atk, dfn = params[:n_teams], params[n_teams : 2 * n_teams]
            gamma, c0, rho = params[2 * n_teams], params[2 * n_teams + 1], params[2 * n_teams + 2]
            log_lam = np.clip(atk[h_idx] + dfn[a_idx] + gamma * has_fans + c0, -5.0, 3.0)
            log_mu = np.clip(atk[a_idx] + dfn[h_idx] + c0, -5.0, 3.0)
            lam, mu = np.exp(log_lam), np.exp(log_mu)
            tau = _tau_matrix(hg, ag, lam, mu, rho)
            if np.any(tau <= 1e-6):
                return 1e12
            terms = (lam - hg * log_lam) + (mu - ag * log_mu) + log_fact - np.log(tau)
            return float(np.sum(w * terms)) / len(df) + 0.05 * float(np.sum(atk**2) + np.sum(dfn**2)) / n_teams

        x0 = np.zeros(2 * n_teams + 3)
        x0[2 * n_teams], x0[2 * n_teams + 1], x0[2 * n_teams + 2] = 0.25, 0.20, -0.05
        bounds = [(-2.5, 2.5)] * (2 * n_teams) + [(-0.5, 1.0), (-1.0, 1.5), (-0.25, 0.25)]
        res_num = minimize(nll_only, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-11})

        # Compare centered parameters between analytical-grad fit and numerical-grad fit
        atk_num = res_num.x[:n_teams] - np.mean(res_num.x[:n_teams])
        dfn_num = res_num.x[n_teams : 2 * n_teams] - np.mean(res_num.x[n_teams : 2 * n_teams])
        atk_ana = np.array([dc.attack[t] for t in teams])
        dfn_ana = np.array([dc.defense[t] for t in teams])

        np.testing.assert_allclose(atk_ana, atk_num, atol=1e-3)
        np.testing.assert_allclose(dfn_ana, dfn_num, atol=1e-3)
        self.assertAlmostEqual(dc.home_adv, float(res_num.x[2 * n_teams]), places=3)
        self.assertAlmostEqual(dc.rho, float(res_num.x[2 * n_teams + 2]), places=3)

    def test_dixon_coles_fit_no_fans_and_json_roundtrip(self) -> None:
        df = standardize_matches(_make_synthetic_matches())
        dc = DixonColesModel(xi=0.001, l2_reg=0.1).fit(df)
        details_fans = dc.predict_match_details("Arsenal", "Chelsea", no_fans=False)
        details_no_fans = dc.predict_match_details("Arsenal", "Chelsea", no_fans=True)

        probs = details_fans["probs_adh"]
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=9)
        self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))
        self.assertGreater(details_fans["over_2_5"], 0.0)
        self.assertLess(details_fans["over_2_5"], 1.0)
        # Positive home_adv means home expected goals drop when no_fans=True
        if dc.home_adv > 0:
            self.assertGreater(details_fans["expected_home_goals"], details_no_fans["expected_home_goals"])

        # Unseen / promoted club handled gracefully
        unseen = dc.predict_match_details("Arsenal", "Luton")
        self.assertAlmostEqual(float(unseen["probs_adh"].sum()), 1.0, places=9)

        # Pure JSON roundtrip matches exactly
        dc_reloaded = DixonColesModel.from_dict(dc.to_dict())
        reloaded = dc_reloaded.predict_match_details("Arsenal", "Chelsea")
        np.testing.assert_allclose(reloaded["probs_adh"], probs, atol=1e-12)

    def test_dixon_coles_walk_forward_no_same_day_leakage_and_unsorted_alignment(self) -> None:
        df = standardize_matches(_make_synthetic_matches())
        train_df = df.iloc[:5].copy()
        test_same_day = pd.DataFrame(
            [
                {"Date": pd.Timestamp("2021-08-14"), "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 1, "FTAG": 0, "FTR": "H"},
                {"Date": pd.Timestamp("2021-08-14"), "HomeTeam": "Burnley", "AwayTeam": "Leeds", "FTHG": 0, "FTAG": 0, "FTR": "D"},
                {"Date": pd.Timestamp("2021-09-25"), "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTHG": 2, "FTAG": 1, "FTR": "H"},
            ]
        )
        # Mutate the second same-day match drastically; first same-day match prediction must be unchanged
        test_mut = test_same_day.copy()
        test_mut.loc[1, "FTHG"] = 10
        test_mut.loc[1, "FTR"] = "H"

        p1 = DixonColesModel(l2_reg=0.1).predict_walk_forward(train_df, test_same_day, refit_interval_days=1)
        p2 = DixonColesModel(l2_reg=0.1).predict_walk_forward(train_df, test_mut, refit_interval_days=1)
        np.testing.assert_allclose(p1[0], p2[0], atol=1e-12)

        # Passing test_df in reversed order must return properly re-aligned predictions
        p_rev = DixonColesModel(l2_reg=0.1).predict_walk_forward(
            train_df, test_same_day.iloc[::-1].reset_index(drop=True), refit_interval_days=28
        )
        p_fwd = DixonColesModel(l2_reg=0.1).predict_walk_forward(train_df, test_same_day, refit_interval_days=28)
        np.testing.assert_allclose(p_rev[::-1], p_fwd, atol=1e-12)

    def test_ensemble_pure_json_save_load_and_schema_validation(self) -> None:
        base = compute_features(_make_synthetic_matches())
        df = pd.concat([base] * 10, ignore_index=True)
        X = df[FEATURE_COLUMNS]
        y = encode_targets(df["FTR"])

        dc = DixonColesModel().fit(df)
        lr = JsonLogisticModel(c_reg=0.1).fit(X, y)
        xgb_m = fit_regularized_xgb(X, y)

        ens = CalibratedEnsemble(dc, lr, xgb_m, [0.34, 0.33, 0.33], temperature=1.05)
        before = ens.predict_fixture(X.iloc[[0]], "Arsenal", "Chelsea")

        # Shuffled column order must give identical predictions
        shuffled_X = X.iloc[[0]][list(reversed(FEATURE_COLUMNS))]
        shuffled_out = ens.predict_fixture(shuffled_X, "Arsenal", "Chelsea")
        for k in ("A", "D", "H"):
            self.assertAlmostEqual(before["probs"][k], shuffled_out["probs"][k], places=9)

        # Missing required feature column must raise ValueError
        with self.assertRaises(ValueError):
            ens.predict_fixture(X.iloc[[0]].drop(columns=["elo_diff"]), "Arsenal", "Chelsea")

        with tempfile.TemporaryDirectory() as tmpdir:
            b_path = os.path.join(tmpdir, "bundle.json")
            x_path = os.path.join(tmpdir, "xgb.json")
            s_path = os.path.join(tmpdir, "schema.json")
            ens.save(bundle_path=b_path, xgb_path=x_path, schema_path=s_path)

            loaded = CalibratedEnsemble.load(bundle_path=b_path)
            after = loaded.predict_fixture(X.iloc[[0]], "Arsenal", "Chelsea")
            for k in ("A", "D", "H"):
                self.assertAlmostEqual(before["probs"][k], after["probs"][k], places=6)

    def test_dropna_regression_preserves_rows_with_missing_bookmaker_odds(self) -> None:
        """Regression test: NaNs in unused bookmaker odds must NEVER drop training matches."""
        feats = compute_features(_make_synthetic_matches())
        feats["IWH"] = np.nan
        feats["IWCH"] = np.nan
        # Corrupt one row's target FTR to ensure required-column NaNs ARE dropped
        feats.loc[0, "FTR"] = np.nan

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "processed.csv")
            feats.to_csv(csv_path, index=False)
            loaded = _load_clean_training_df(csv_path)
            # Only row 0 (missing FTR) should be dropped; all 7 remaining rows with NaN IWH stay
            self.assertEqual(len(loaded), len(feats) - 1)

    def test_optimize_blend_and_temperature_downweights_bad_model(self) -> None:
        """Optimizer should assign higher weight to accurate model and downweight an inverted one."""
        rng = np.random.default_rng(42)
        y = rng.integers(0, 3, size=300)
        good = np.full((300, 3), 0.10)
        good[np.arange(300), y] = 0.80
        bad = np.full((300, 3), 0.45)
        bad[np.arange(300), y] = 0.10

        weights, temp = optimize_blend_and_temperature([good, bad], y)
        self.assertAlmostEqual(sum(weights), 1.0, places=6)
        self.assertGreater(weights[0], 0.85)
        self.assertLess(weights[1], 0.15)
        self.assertGreater(temp, 0.0)

        p_blended = blend_and_calibrate([good, bad], weights, temperature=temp)
        np.testing.assert_allclose(p_blended.sum(axis=1), 1.0, atol=1e-9)


class TestInferenceAndCLI(unittest.TestCase):
    def test_ambiguous_team_names_and_fuzzy_suggestions(self) -> None:
        teams = ["Arsenal", "Man City", "Man United", "Newcastle", "Sheffield United", "Tottenham"]

        # Ambiguous substring 'man' must NOT pick 'Man City' silently
        resolved, cands = resolve_team_name("man", teams)
        self.assertIsNone(resolved)
        self.assertEqual(cands, ["Man City", "Man United"])

        # Ambiguous substring 'united' must list both United clubs
        resolved_u, cands_u = resolve_team_name("united", teams)
        self.assertIsNone(resolved_u)
        self.assertEqual(cands_u, ["Man United", "Sheffield United"])

        # Typo should return fuzzy suggestion, NOT silently auto-select
        resolved_typo, cands_typo = resolve_team_name("Arsnal", teams)
        self.assertIsNone(resolved_typo)
        self.assertIn("Arsenal", cands_typo)

        # Exact & alias matches resolve unambiguously
        self.assertEqual(resolve_team_name("man utd", teams)[0], "Man United")
        self.assertEqual(resolve_team_name("spurs", teams)[0], "Tottenham")
        self.assertEqual(resolve_team_name("arsenal", teams)[0], "Arsenal")

    def test_ev_report_math_and_invalid_odds_rejected(self) -> None:
        probs = {"H": 0.60, "D": 0.25, "A": 0.15}
        odds = {"H": 2.00, "D": 3.50, "A": 5.50}
        report = compute_ev_report(probs, odds)
        by_out = {r["outcome"]: r for r in report}
        self.assertAlmostEqual(by_out["H"]["ev"], 0.20, places=6)
        self.assertLess(by_out["A"]["ev"], 0.0)
        self.assertEqual(by_out["A"]["quarter_kelly_stake"], 0.0)

        # Odds <= 1.0 are invalid decimal odds and must raise ValueError
        with self.assertRaises(ValueError):
            compute_ev_report(probs, {"H": 1.0, "D": 3.5, "A": 5.5})
        with self.assertRaises(ValueError):
            compute_ev_report(probs, {"H": 2.0, "D": -1.5, "A": 5.5})

    def test_predict_match_rejects_missing_bundle_and_same_team(self) -> None:
        # Missing bundle returns None cleanly
        res_missing = predict_match(
            "Arsenal", "Chelsea", offline=True, bundle_path="/nonexistent/bundle.json"
        )
        self.assertIsNone(res_missing)

        # Same team matchup rejected cleanly
        base = compute_features(_make_synthetic_matches())
        df = pd.concat([base] * 10, ignore_index=True)
        X, y = df[FEATURE_COLUMNS], encode_targets(df["FTR"])
        ens = CalibratedEnsemble(
            DixonColesModel().fit(df),
            JsonLogisticModel(c_reg=0.1).fit(X, y),
            fit_regularized_xgb(X, y),
            [0.34, 0.33, 0.33],
            1.0,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            b_path = os.path.join(tmpdir, "bundle.json")
            x_path = os.path.join(tmpdir, "xgb.json")
            s_path = os.path.join(tmpdir, "schema.json")
            r_path = os.path.join(tmpdir, "raw.csv")
            ens.save(b_path, x_path, s_path)
            _make_synthetic_matches().to_csv(r_path, index=False)

            res_same = predict_match(
                "Arsenal", "Arsenal", offline=True, bundle_path=b_path, raw_path=r_path
            )
            self.assertIsNone(res_same)

    def test_cli_parser_subcommands(self) -> None:
        parser = cli_main.build_parser()
        args_dl = parser.parse_args(["download", "--seasons", "2223", "2324", "--no-live"])
        self.assertEqual(args_dl.command, "download")
        self.assertEqual(args_dl.seasons, ["2223", "2324"])
        self.assertTrue(args_dl.no_live)

        args_pred = parser.parse_args(
            [
                "predict",
                "--home",
                "Arsenal",
                "--away",
                "Chelsea",
                "--odds-home",
                "1.8",
                "--odds-over",
                "1.75",
                "--odds-under",
                "2.10",
                "--odds-btts-yes",
                "1.95",
                "--odds-btts-no",
                "1.85",
                "--offline",
            ]
        )
        self.assertEqual(args_pred.command, "predict")
        self.assertEqual(args_pred.home, "Arsenal")
        self.assertEqual(args_pred.odds_home, 1.8)
        self.assertEqual(args_pred.odds_over, 1.75)
        self.assertEqual(args_pred.odds_under, 2.10)
        self.assertEqual(args_pred.odds_btts_yes, 1.95)
        self.assertEqual(args_pred.odds_btts_no, 1.85)
        self.assertTrue(args_pred.offline)

        # Partial 2-way odds pair must be rejected cleanly
        self.assertIsNone(
            predict_match("Arsenal", "Chelsea", odds_over=1.80, offline=True)
        )
        self.assertIsNone(
            predict_match("Arsenal", "Chelsea", odds_btts_yes=1.95, offline=True)
        )

    def test_two_way_ev_risk_tiers_and_5pct_same_match_exposure_cap(self) -> None:
        self.assertEqual(classify_risk_tier(0.60), "LOW")
        self.assertEqual(classify_risk_tier(0.45), "MODERATE")
        self.assertEqual(classify_risk_tier(0.25), "HIGH")

        rep = compute_market_ev_report(
            probs={"over": 0.60, "under": 0.40},
            odds={"over": 2.00, "under": 2.00},
            outcomes=("over", "under"),
            kelly_fraction=0.25,
            max_stake=0.05,
        )
        self.assertAlmostEqual(rep["overround"], 0.0, places=6)
        by_out = {r["outcome"]: r for r in rep["rows"]}
        self.assertAlmostEqual(by_out["over"]["ev"], 0.20, places=6)
        self.assertAlmostEqual(by_out["over"]["loss_prob"], 0.40, places=6)
        # Std dev = 2.0 * sqrt(0.6 * 0.4) = 2.0 * sqrt(0.24)
        self.assertAlmostEqual(by_out["over"]["return_std_dev"], 2.0 * np.sqrt(0.24), places=6)
        self.assertEqual(by_out["over"]["risk_tier"], "LOW")
        self.assertEqual(by_out["under"]["risk_tier"], "MODERATE")

        # Two strong +EV markets each hitting 5% cap individually -> combined 10% raw must scale to 5%
        bundle = build_multi_market_ev_bundle(
            market_inputs={
                "over_under_2_5": ({"over": 0.65, "under": 0.35}, {"over": 2.00, "under": 2.00}),
                "btts": ({"yes": 0.65, "no": 0.35}, {"yes": 2.00, "no": 2.00}),
            },
            ev_threshold=0.03,
            kelly_fraction=0.25,
            max_stake=0.05,
            total_match_stake_cap=0.05,
        )
        self.assertEqual(bundle["recommended_markets"], ["over_under_2_5", "btts"])
        self.assertAlmostEqual(bundle["combined_raw_stake"], 0.10, places=6)
        self.assertAlmostEqual(bundle["combined_capped_stake"], 0.05, places=6)
        self.assertAlmostEqual(bundle["over_under_2_5"]["recommended_adjusted_stake"], 0.025, places=6)
        self.assertAlmostEqual(bundle["btts"]["recommended_adjusted_stake"], 0.025, places=6)
        self.assertIsNotNone(bundle["correlation_notice"])

    def test_binary_evaluation_and_devig_binary_odds(self) -> None:
        y = np.array([1, 1, 0, 0])
        p = np.array([0.5, 0.5, 0.5, 0.5])
        metrics = evaluate_binary_predictions(y, p)
        self.assertAlmostEqual(metrics["brier"], 0.25, places=6)
        self.assertAlmostEqual(metrics["ece"], 0.0, places=6)

        df = pd.DataFrame({"Avg>2.5": [1.80, np.nan], "Avg<2.5": [2.10, 2.00]})
        p_over, mask = devig_binary_odds(df, ("Avg>2.5", "Avg<2.5"))
        self.assertEqual(mask.tolist(), [True, False])
        expected_p = (1.0 / 1.80) / ((1.0 / 1.80) + (1.0 / 2.10))
        self.assertAlmostEqual(float(p_over[0]), expected_p, places=6)


if __name__ == "__main__":
    unittest.main()
