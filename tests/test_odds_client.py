"""Unit tests for the hardened, TTL-cached OddsApiClient and Odds API v4 parser."""

from __future__ import annotations

import json
import logging
import unittest
from unittest.mock import MagicMock, patch

import requests

from src.web.odds_client import (
    MAX_ODDS_BYTES,
    OddsApiClient,
    _parse_regions,
    _parse_ttl,
    _sanitize_error,
    parse_odds_api_events,
    resolve_odds_api_team,
)

VALID_TEAMS = {
    "Arsenal",
    "Bournemouth",
    "Brighton",
    "Chelsea",
    "Liverpool",
    "Man City",
    "Man United",
    "Newcastle",
    "Nott'm Forest",
    "Tottenham",
    "West Ham",
    "Wolves",
}


def _sample_events() -> list[dict]:
    return [
        {
            "id": "ev-late",
            "commence_time": "2026-12-20T16:30:00Z",
            "home_team": "Wolverhampton Wanderers",
            "away_team": "Nottingham Forest",
            "bookmakers": [
                {
                    "key": "betway",
                    "title": "Betway",
                    "last_update": "2026-12-18T12:00:00Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Wolverhampton Wanderers", "price": 2.40},
                                {"name": "Draw", "price": 3.20},
                                {"name": "Nottingham Forest", "price": 3.00},
                            ],
                        },
                        {
                            "key": "totals",
                            "outcomes": [
                                # Non-2.5 lines MUST be ignored
                                {"name": "Over", "point": 1.5, "price": 1.30},
                                {"name": "Under", "point": 1.5, "price": 3.40},
                                {"name": "Over", "point": 2.5, "price": 2.05},
                                {"name": "Under", "point": 2.5, "price": 1.78},
                                {"name": "Over", "point": 3.5, "price": 3.60},
                                {"name": "Under", "point": 3.5, "price": 1.28},
                            ],
                        },
                    ],
                },
                {
                    "key": "bet365",
                    "title": "Bet365",
                    "last_update": "2026-12-18T12:05:00Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Wolverhampton Wanderers", "price": 2.50},
                                {"name": "Draw", "price": 3.30},
                                {"name": "Nottingham Forest", "price": 2.90},
                            ],
                        },
                        {
                            # Only 3.5 line -> should NOT populate over_under_2_5_odds
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "point": 3.5, "price": 3.50},
                                {"name": "Under", "point": 3.5, "price": 1.30},
                            ],
                        },
                    ],
                },
            ],
        },
        {
            "id": "ev-early",
            "commence_time": "2026-12-19T15:00:00Z",
            "home_team": "Arsenal",
            "away_team": "Manchester United",
            "bookmakers": [
                {
                    "key": "bwin",
                    "title": "Bwin",
                    "last_update": "2026-12-18T11:30:00Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Arsenal", "price": 1.55},
                                {"name": "Draw", "price": 4.20},
                                {"name": "Manchester United", "price": 5.80},
                            ],
                        },
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "point": 2.5, "price": 1.72},
                                {"name": "Under", "point": 2.5, "price": 2.15},
                            ],
                        },
                    ],
                }
            ],
        },
        {
            # Unknown club must be skipped cleanly
            "id": "ev-unknown",
            "commence_time": "2026-12-21T15:00:00Z",
            "home_team": "Unknown FC",
            "away_team": "Arsenal",
            "bookmakers": [],
        },
    ]


def _mock_http_response(payload: list[dict] | bytes, remaining: str = "482") -> MagicMock:
    raw_bytes = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.headers = {"x-requests-remaining": remaining}
    resp.iter_content.return_value = [raw_bytes]
    return resp


class TestOddsApiClient(unittest.TestCase):
    def test_resolve_team_names_and_config_parsers(self) -> None:
        self.assertEqual(resolve_odds_api_team("Manchester United", VALID_TEAMS), "Man United")
        self.assertEqual(resolve_odds_api_team("Nottingham Forest", VALID_TEAMS), "Nott'm Forest")
        self.assertEqual(resolve_odds_api_team("Wolverhampton Wanderers", VALID_TEAMS), "Wolves")
        self.assertEqual(resolve_odds_api_team("AFC Bournemouth", VALID_TEAMS), "Bournemouth")
        self.assertEqual(resolve_odds_api_team("Brighton & Hove Albion", VALID_TEAMS), "Brighton")
        self.assertEqual(resolve_odds_api_team("arsenal", VALID_TEAMS), "Arsenal")
        self.assertIsNone(resolve_odds_api_team("Not A Real Club FC", VALID_TEAMS))

        # Region allow-list strips invalid entries
        self.assertEqual(_parse_regions("uk,invalid,eu,uk"), "uk,eu")
        self.assertEqual(_parse_regions("bogus"), "uk,eu")

        # TTL bounds clamping
        self.assertEqual(_parse_ttl(10), 300)
        self.assertEqual(_parse_ttl(999999), 86400)
        self.assertEqual(_parse_ttl("not-an-int"), 1800)

        # Error sanitizer scrubs apiKey secrets
        leaked = "401 Client Error for url: https://api.the-odds-api.com/v4/sports/soccer_epl/odds?apiKey=SUPERSECRET99&regions=uk"
        sanitized = _sanitize_error(leaked)
        self.assertNotIn("SUPERSECRET99", sanitized)
        self.assertIn("apiKey=[REDACTED]", sanitized)

    def test_parse_events_canonical_names_totals_filter_and_market_average(self) -> None:
        parsed = parse_odds_api_events(
            events=_sample_events(),
            valid_teams=VALID_TEAMS,
            cached_at_utc="2026-12-18T12:10:00+00:00",
            cache_ttl_seconds=1800,
        )
        self.assertTrue(parsed.available)
        # Unknown FC fixture dropped; chronological sorting puts Arsenal vs Man United first
        self.assertEqual(len(parsed.fixtures), 2)
        f0, f1 = parsed.fixtures

        self.assertEqual(f0.home_team, "Arsenal")
        self.assertEqual(f0.away_team, "Man United")
        self.assertEqual(f0.match_date, "2026-12-19")
        self.assertEqual([b.key for b in f0.bookmakers], ["market_average", "bwin"])

        self.assertEqual(f1.home_team, "Wolves")
        self.assertEqual(f1.away_team, "Nott'm Forest")
        self.assertEqual(f1.match_date, "2026-12-20")
        # Market average first, then alphabetical firms (Bet365, Betway)
        self.assertEqual([b.key for b in f1.bookmakers], ["market_average", "bet365", "betway"])

        avg_entry, bet365_entry, betway_entry = f1.bookmakers
        # Bet365 only had 3.5 totals -> over_under_2_5_odds must be None
        self.assertIsNone(bet365_entry.over_under_2_5_odds)
        # Betway had 1.5, 2.5, 3.5 -> must pick strictly 2.5
        self.assertIsNotNone(betway_entry.over_under_2_5_odds)
        self.assertAlmostEqual(betway_entry.over_under_2_5_odds.over, 2.05)  # type: ignore[union-attr]
        self.assertAlmostEqual(betway_entry.over_under_2_5_odds.under, 1.78)  # type: ignore[union-attr]

        # Market average 1X2 averages Bet365 + Betway; O/U 2.5 averages Betway only
        self.assertAlmostEqual(avg_entry.odds_1x2.H, 2.45)  # type: ignore[union-attr]
        self.assertAlmostEqual(avg_entry.odds_1x2.D, 3.25)  # type: ignore[union-attr]
        self.assertAlmostEqual(avg_entry.odds_1x2.A, 2.95)  # type: ignore[union-attr]
        self.assertAlmostEqual(avg_entry.over_under_2_5_odds.over, 2.05)  # type: ignore[union-attr]

        # Global available bookmakers summary lists Market Average first then alphabetical
        self.assertEqual(
            [b.key for b in parsed.available_bookmakers],
            ["market_average", "bet365", "betway", "bwin"],
        )

    def test_unconfigured_client_degrades_gracefully_without_http(self) -> None:
        client = OddsApiClient(api_key="")
        self.assertFalse(client.is_configured)
        with patch("src.web.odds_client.requests.get") as mock_get:
            res = client.get_upcoming_fixtures(VALID_TEAMS)
            mock_get.assert_not_called()
        self.assertFalse(res.available)
        self.assertEqual(res.fixtures, [])
        self.assertIn("ODDS_API_KEY", res.message or "")

    def test_ttl_caching_and_stale_cache_fallback(self) -> None:
        client = OddsApiClient(api_key="TEST_SECRET_KEY", regions="uk,eu", cache_ttl_seconds=600)

        with patch("src.web.odds_client.requests.get", return_value=_mock_http_response(_sample_events())) as mock_get:
            first = client.get_upcoming_fixtures(VALID_TEAMS)
            second = client.get_upcoming_fixtures(VALID_TEAMS)
            self.assertEqual(mock_get.call_count, 1)
            self.assertTrue(first.available)
            self.assertEqual(len(second.fixtures), 2)

        # Force cache expiry and simulate upstream HTTP error carrying the secret key
        client._cached_mono -= 1000.0
        err = requests.HTTPError(
            "429 Too Many Requests for url: https://api.the-odds-api.com/v4/sports/soccer_epl/odds?apiKey=TEST_SECRET_KEY"
        )
        with (
            patch("src.web.odds_client.requests.get", side_effect=err),
            self.assertLogs("epl_predictor.odds", level=logging.WARNING) as cm,
        ):
            fallback = client.get_upcoming_fixtures(VALID_TEAMS)

        # Serves stale cached fixtures cleanly and scrubs secret from logs
        self.assertTrue(fallback.available)
        self.assertEqual(len(fallback.fixtures), 2)
        self.assertIn("cached", (fallback.message or "").lower())
        joined_logs = "\n".join(cm.output)
        self.assertNotIn("TEST_SECRET_KEY", joined_logs)
        self.assertIn("apiKey=[REDACTED]", joined_logs)

    def test_cold_failure_and_oversized_response_protection(self) -> None:
        client = OddsApiClient(api_key="ANOTHER_SECRET_999", cache_ttl_seconds=600)
        err = requests.HTTPError("401 Unauthorized: ?apiKey=ANOTHER_SECRET_999&regions=uk")
        with (
            patch("src.web.odds_client.requests.get", side_effect=err),
            self.assertLogs("epl_predictor.odds", level=logging.WARNING) as cm,
        ):
            res = client.get_upcoming_fixtures(VALID_TEAMS)

        self.assertFalse(res.available)
        self.assertEqual(res.fixtures, [])
        self.assertNotIn("ANOTHER_SECRET_999", res.message or "")
        self.assertNotIn("ANOTHER_SECRET_999", "\n".join(cm.output))

        # Oversized body > 2 MB rejected safely
        oversized = _mock_http_response(b"x" * (MAX_ODDS_BYTES + 1024))
        with (
            patch("src.web.odds_client.requests.get", return_value=oversized),
            self.assertLogs("epl_predictor.odds", level=logging.WARNING),
        ):
            res_big = client.get_upcoming_fixtures(VALID_TEAMS)
        self.assertFalse(res_big.available)


if __name__ == "__main__":
    unittest.main()
