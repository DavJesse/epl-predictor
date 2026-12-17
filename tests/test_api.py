"""API parity, OpenAPI schema drift, and security verification tests for src/web."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pandas as pd
import yaml

from scripts.export_openapi import build_openapi_30_schema
from src.config import ENSEMBLE_BUNDLE_PATH, PROJECT_ROOT, RAW_DATA_PATH
from src.data.loader import load_raw_data
from src.features.build_features import extract_upcoming_match_features
from src.models.train_ensemble import CalibratedEnsemble
from src.predict import build_multi_market_ev_bundle, compute_ev_report
from src.web.app import create_app
from src.web.odds_client import OddsApiClient
from src.web.security import SlidingWindowRateLimiter, parse_allowed_hosts, parse_allowed_origins
from src.web.service import PredictorService


class TestReadOnlyWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = PredictorService(
            bundle_path=ENSEMBLE_BUNDLE_PATH,
            raw_path=RAW_DATA_PATH,
        )
        cls.app = create_app(
            service=cls.service,
            rate_limiter=SlidingWindowRateLimiter(predict_limit=500, read_limit=500),
            frontend_dist_dir="__nonexistent__",
        )
        cls.client = TestClient(cls.app, base_url="http://localhost")

    def test_health_teams_and_benchmarks_endpoints(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        h = r_health.json()
        self.assertEqual(h["status"], "ok")
        self.assertGreater(h["n_matches"], 1000)
        self.assertGreaterEqual(h["active_team_count"], 20)

        r_teams = self.client.get("/api/teams")
        self.assertEqual(r_teams.status_code, 200)
        t = r_teams.json()
        self.assertGreaterEqual(len(t["active_teams"]), 20)
        active_names = {row["name"] for row in t["active_teams"]}
        self.assertIn("Arsenal", active_names)

        r_bench = self.client.get("/api/benchmarks")
        self.assertEqual(r_bench.status_code, 200)
        b = r_bench.json()
        self.assertEqual(b["ensemble"]["name"], "Calibrated Ensemble")
        self.assertGreater(b["feature_count"], 20)
        self.assertGreaterEqual(len(b["market_benchmarks"]), 1)
        self.assertIsNotNone(b["goal_market_benchmarks"])
        self.assertEqual(
            b["goal_market_benchmarks"]["over_under_2_5"]["dixon_coles"]["name"],
            "Dixon-Coles Over/Under 2.5",
        )
        self.assertEqual(
            b["goal_market_benchmarks"]["btts"]["dixon_coles"]["name"],
            "Dixon-Coles BTTS",
        )

    def test_predict_cli_parity_and_ev_math(self) -> None:
        payload = {
            "home_team": "Arsenal",
            "away_team": "Man United",
            "match_date": "2026-12-19",
            "odds": {"H": 1.37, "D": 5.60, "A": 7.60},
            "ev_threshold": 0.03,
            "kelly_fraction": 0.25,
        }
        resp = self.client.post("/api/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        # Compare directly against CLI pipeline functions
        hist_df = load_raw_data(RAW_DATA_PATH)
        ens = CalibratedEnsemble.load(ENSEMBLE_BUNDLE_PATH)
        feat_row, _ = extract_upcoming_match_features(
            history_df=hist_df,
            home_team="Arsenal",
            away_team="Man United",
            match_date=pd.Timestamp("2026-12-19"),
            season_id="2627",
        )
        cli_forecast = ens.predict_fixture(feat_row, "Arsenal", "Man United")
        cli_ev = compute_ev_report(cli_forecast["probs"], {"H": 1.37, "D": 5.60, "A": 7.60})

        for k in ("H", "D", "A"):
            self.assertAlmostEqual(body["forecast"]["probs"][k], cli_forecast["probs"][k], places=6)
        self.assertAlmostEqual(
            body["forecast"]["expected_home_goals"], cli_forecast["expected_home_goals"], places=4
        )
        self.assertAlmostEqual(
            body["forecast"]["expected_away_goals"], cli_forecast["expected_away_goals"], places=4
        )
        self.assertAlmostEqual(body["forecast"]["over_2_5"], cli_forecast["over_2_5"], places=5)
        self.assertAlmostEqual(body["forecast"]["btts"], cli_forecast["btts"], places=5)

        # 6x6 scoreline matrix
        mat = body["forecast"]["scoreline_matrix"]
        self.assertEqual(len(mat), 6)
        self.assertTrue(all(len(row) == 6 for row in mat))

        # EV parity
        api_ev_by_out = {r["outcome"]: r for r in body["ev_analysis"]["rows"]}
        for cli_row in cli_ev:
            out = cli_row["outcome"]
            self.assertAlmostEqual(api_ev_by_out[out]["ev"], cli_row["ev"], places=5)
            self.assertAlmostEqual(
                api_ev_by_out[out]["suggested_stake"], cli_row["quarter_kelly_stake"], places=5
            )
            self.assertAlmostEqual(
                api_ev_by_out[out]["return_std_dev"], cli_row["return_std_dev"], places=5
            )
            self.assertEqual(api_ev_by_out[out]["risk_tier"], cli_row["risk_tier"])

        # Backward compatibility: legacy 1X2-only request populates market_ev.match_result_1x2 only
        self.assertIsNotNone(body["market_ev"]["match_result_1x2"])
        self.assertIsNone(body["market_ev"]["over_under_2_5"])
        self.assertIsNone(body["market_ev"]["btts"])

    def test_multi_market_predict_btts_and_over_under_parity_and_cap(self) -> None:
        payload = {
            "home_team": "Arsenal",
            "away_team": "Man United",
            "match_date": "2026-12-19",
            "odds": {"H": 1.37, "D": 5.60, "A": 7.60},
            "over_under_2_5_odds": {"over": 2.20, "under": 1.75},
            "btts_odds": {"yes": 2.40, "no": 1.65},
            "ev_threshold": 0.03,
            "kelly_fraction": 0.25,
        }
        resp = self.client.post("/api/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        # Verify forecast exposes fair odds for Over/Under 2.5 and BTTS
        ou_fc = body["forecast"]["over_under_2_5"]
        btts_fc = body["forecast"]["btts_market"]
        self.assertAlmostEqual(ou_fc["probs"]["over"] + ou_fc["probs"]["under"], 1.0, places=5)
        self.assertAlmostEqual(btts_fc["probs"]["yes"] + btts_fc["probs"]["no"], 1.0, places=5)
        self.assertAlmostEqual(ou_fc["fair_odds"]["over"], 1.0 / ou_fc["probs"]["over"], places=3)
        self.assertAlmostEqual(btts_fc["fair_odds"]["yes"], 1.0 / btts_fc["probs"]["yes"], places=3)

        # Verify exact parity with build_multi_market_ev_bundle
        expected = build_multi_market_ev_bundle(
            market_inputs={
                "match_result_1x2": (body["forecast"]["probs"], payload["odds"]),
                "over_under_2_5": (ou_fc["probs"], payload["over_under_2_5_odds"]),
                "btts": (btts_fc["probs"], payload["btts_odds"]),
            },
            ev_threshold=0.03,
            kelly_fraction=0.25,
            max_stake=0.05,
            total_match_stake_cap=0.05,
        )
        mev = body["market_ev"]
        self.assertLessEqual(mev["combined_capped_stake"], 0.05 + 1e-6)
        self.assertAlmostEqual(mev["combined_capped_stake"], expected["combined_capped_stake"], places=5)
        self.assertEqual(mev["recommended_markets"], expected["recommended_markets"])
        self.assertIsNotNone(mev["over_under_2_5"])
        self.assertIsNotNone(mev["btts"])
        if len(mev["recommended_markets"]) >= 2:
            self.assertIsNotNone(mev["correlation_notice"])

    def test_openapi_api_yml_matches_live_schema(self) -> None:
        api_yml_path = os.path.join(PROJECT_ROOT, "docs", "api.yml")
        self.assertTrue(os.path.exists(api_yml_path), "docs/api.yml must exist.")
        with open(api_yml_path, "r", encoding="utf-8") as f:
            disk_schema = yaml.safe_load(f)
        live_schema = build_openapi_30_schema(self.app)
        self.assertEqual(disk_schema.get("openapi"), "3.0.3")
        self.assertEqual(disk_schema, live_schema)

    def test_input_validation_and_injection_fuzzing(self) -> None:
        bad_payloads = [
            {"home_team": "Arsenal", "away_team": "Arsenal"},
            {"home_team": "<script>alert(1)</script>", "away_team": "Chelsea"},
            {"home_team": "../../etc/passwd", "away_team": "Chelsea"},
            {"home_team": "Arsenal", "away_team": "Chelsea", "unexpected_field": 123},
            {"home_team": "Arsenal", "away_team": "Chelsea", "odds": {"H": 1.0, "D": 3.5, "A": 4.0}},
            {"home_team": "Arsenal", "away_team": "Chelsea", "odds": {"H": -2.0, "D": 3.5, "A": 4.0}},
            {"home_team": "Arsenal", "away_team": "Chelsea", "over_under_2_5_odds": {"over": 1.80}},
            {"home_team": "Arsenal", "away_team": "Chelsea", "over_under_2_5_odds": {"over": 1.01, "under": 2.0}},
            {"home_team": "Arsenal", "away_team": "Chelsea", "btts_odds": {"yes": 2.00}},
            {"home_team": "Arsenal", "away_team": "Chelsea", "btts_odds": {"yes": 2.00, "no": 1001.0}},
            {"home_team": "Arsenal", "away_team": "Chelsea", "btts_odds": {"yes": 2.00, "no": 1.80, "extra": 1.5}},
            {"home_team": "Arsenal", "away_team": "Chelsea", "match_date": "not-a-date"},
        ]
        for payload in bad_payloads:
            r = self.client.post("/api/predict", json=payload)
            self.assertEqual(r.status_code, 422, f"Expected 422 for payload {payload}, got {r.status_code}")

    def test_security_headers_method_allowlist_cors_and_trusted_host(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        csp = r.headers.get("content-security-policy", "")
        self.assertIn("default-src 'self'", csp)
        self.assertIn("script-src 'self'", csp)
        self.assertIn("style-src-elem 'self'", csp)
        self.assertIn("object-src 'none'", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertNotIn("unsafe-eval", csp)
        # Ensure script-src never permits unsafe-inline
        script_directive = next(
            (part.strip() for part in csp.split(";") if part.strip().startswith("script-src")), ""
        )
        self.assertNotIn("unsafe-inline", script_directive)
        self.assertEqual(r.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(r.headers.get("x-frame-options"), "DENY")
        self.assertEqual(r.headers.get("referrer-policy"), "no-referrer")
        self.assertIn("camera=()", r.headers.get("permissions-policy", ""))
        self.assertEqual(r.headers.get("cache-control"), "no-store")

        # Disallowed methods return 405
        self.assertEqual(self.client.delete("/api/predict").status_code, 405)
        self.assertEqual(self.client.put("/api/health").status_code, 405)

        # Disallowed CORS origin is not echoed and never wildcard
        r_bad_origin = self.client.get("/api/health", headers={"Origin": "https://evil.example"})
        self.assertIsNone(r_bad_origin.headers.get("access-control-allow-origin"))

        # Allowed CORS origin is echoed explicitly
        r_ok_origin = self.client.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"})
        self.assertEqual(r_ok_origin.headers.get("access-control-allow-origin"), "http://127.0.0.1:5173")

        # Wildcard '*' is stripped from env parsers
        self.assertNotIn("*", parse_allowed_origins("*, https://demo.example"))
        self.assertNotIn("*", parse_allowed_hosts("*, demo.example"))

        # Render's automatic RENDER_EXTERNAL_HOSTNAME is honored safely without wildcards
        prev_render = os.environ.get("RENDER_EXTERNAL_HOSTNAME")
        try:
            os.environ["RENDER_EXTERNAL_HOSTNAME"] = "epl-demo.onrender.com"
            self.assertIn("epl-demo.onrender.com", parse_allowed_hosts())
            self.assertIn("https://epl-demo.onrender.com", parse_allowed_origins())
        finally:
            if prev_render is None:
                os.environ.pop("RENDER_EXTERNAL_HOSTNAME", None)
            else:
                os.environ["RENDER_EXTERNAL_HOSTNAME"] = prev_render

        # Untrusted Host header rejected with 400
        evil_client = TestClient(self.app, base_url="http://evil.example")
        self.assertEqual(evil_client.get("/api/health").status_code, 400)

    def test_rate_limiter_enforces_429(self) -> None:
        tight_app = create_app(
            service=self.service,
            rate_limiter=SlidingWindowRateLimiter(predict_limit=2, read_limit=10, window_seconds=60),
            frontend_dist_dir="__nonexistent__",
        )
        client = TestClient(tight_app, base_url="http://localhost")
        req = {"home_team": "Arsenal", "away_team": "Chelsea"}
        self.assertEqual(client.post("/api/predict", json=req).status_code, 200)
        self.assertEqual(client.post("/api/predict", json=req).status_code, 200)
        third = client.post("/api/predict", json=req)
        self.assertEqual(third.status_code, 429)
        self.assertIn("retry-after", third.headers)

    def test_spa_static_serving_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dist_dir = os.path.join(tmpdir, "dist")
            os.makedirs(dist_dir, exist_ok=True)
            with open(os.path.join(dist_dir, "index.html"), "w", encoding="utf-8") as f:
                f.write("<html><body>SPA OK</body></html>")
            with open(os.path.join(tmpdir, "secret.txt"), "w", encoding="utf-8") as f:
                f.write("TOP_SECRET")

            spa_app = create_app(
                service=self.service,
                rate_limiter=SlidingWindowRateLimiter(predict_limit=100, read_limit=100),
                frontend_dist_dir=dist_dir,
            )
            client = TestClient(spa_app, base_url="http://localhost")

            # Root serves SPA index.html
            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            self.assertIn("SPA OK", r_root.text)

            # Traversal attempts must never expose files outside dist_dir
            for bad_path in ("/../secret.txt", "/%2e%2e/secret.txt"):
                r_bad = client.get(bad_path)
                self.assertNotIn("TOP_SECRET", r_bad.text)

    def test_upcoming_fixtures_endpoint_unconfigured_and_mocked_live(self) -> None:
        # 1. Unconfigured client returns 200 with available=False
        unconf_app = create_app(
            service=self.service,
            rate_limiter=SlidingWindowRateLimiter(predict_limit=100, read_limit=100),
            odds_client=OddsApiClient(api_key=""),
            frontend_dist_dir="__nonexistent__",
        )
        unconf_client = TestClient(unconf_app, base_url="http://localhost")
        r_unconf = unconf_client.get("/api/upcoming-fixtures")
        self.assertEqual(r_unconf.status_code, 200)
        body_unconf = r_unconf.json()
        self.assertFalse(body_unconf["available"])
        self.assertEqual(body_unconf["fixtures"], [])

        # 2. Mocked configured client maps teams, returns Betway + Market Average, and feeds POST /api/predict
        mock_events = [
            {
                "id": "fixture-001",
                "commence_time": "2026-12-20T15:00:00Z",
                "home_team": "Arsenal",
                "away_team": "Manchester United",
                "bookmakers": [
                    {
                        "key": "betway",
                        "title": "Betway",
                        "last_update": "2026-12-18T10:00:00Z",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Arsenal", "price": 1.60},
                                    {"name": "Draw", "price": 4.10},
                                    {"name": "Manchester United", "price": 5.50},
                                ],
                            },
                            {
                                "key": "totals",
                                "outcomes": [
                                    {"name": "Over", "point": 2.5, "price": 1.78},
                                    {"name": "Under", "point": 2.5, "price": 2.05},
                                ],
                            },
                        ],
                    }
                ],
            }
        ]
        import json as _json

        fake_resp = MagicMock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.headers = {"x-requests-remaining": "490"}
        fake_resp.iter_content.return_value = [_json.dumps(mock_events).encode("utf-8")]

        live_app = create_app(
            service=self.service,
            rate_limiter=SlidingWindowRateLimiter(predict_limit=100, read_limit=100),
            odds_client=OddsApiClient(api_key="MOCK_KEY"),
            frontend_dist_dir="__nonexistent__",
        )
        live_client = TestClient(live_app, base_url="http://localhost")
        with patch("src.web.odds_client.requests.get", return_value=fake_resp):
            r_live = live_client.get("/api/upcoming-fixtures")

        self.assertEqual(r_live.status_code, 200)
        body = r_live.json()
        self.assertTrue(body["available"])
        self.assertEqual(len(body["fixtures"]), 1)
        fix = body["fixtures"][0]
        self.assertEqual(fix["home_team"], "Arsenal")
        self.assertEqual(fix["away_team"], "Man United")
        self.assertEqual(fix["match_date"], "2026-12-20")
        self.assertEqual([b["key"] for b in fix["bookmakers"]], ["market_average", "betway"])

        # Feed the fetched Betway odds straight into POST /api/predict
        betway = fix["bookmakers"][1]
        r_pred = live_client.post(
            "/api/predict",
            json={
                "home_team": fix["home_team"],
                "away_team": fix["away_team"],
                "match_date": fix["match_date"],
                "odds": betway["odds_1x2"],
                "over_under_2_5_odds": betway["over_under_2_5_odds"],
            },
        )
        self.assertEqual(r_pred.status_code, 200)
        pred_body = r_pred.json()
        self.assertIsNotNone(pred_body["market_ev"]["match_result_1x2"])
        self.assertIsNotNone(pred_body["market_ev"]["over_under_2_5"])
        self.assertIsNone(pred_body["market_ev"]["btts"])


if __name__ == "__main__":
    unittest.main()
