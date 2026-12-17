"""Cached, hardened client for The Odds API v4 (upcoming EPL fixtures & multi-bookmaker odds).

Security & quota guarantees:
- Reads ODDS_API_KEY strictly from environment; never logs or returns the key.
- Uses a single hardcoded HTTPS endpoint (no user-controlled URLs -> zero SSRF).
- Protects the 500-credit/month free tier via 30-minute TTL caching + single-flight lock.
- Degrades gracefully when no key is configured, quota is exhausted, or no games are scheduled.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any

import requests

from src.web.schemas import (
    BookmakerOddsEntry,
    BookmakerSummary,
    OddsInput,
    OverUnderOddsInput,
    UpcomingFixture,
    UpcomingFixturesResponse,
)

logger = logging.getLogger("epl_predictor.odds")

ODDS_API_EPL_URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds"
ALLOWED_REGIONS = frozenset({"uk", "eu", "us", "au"})
DEFAULT_REGIONS = "uk,eu"
DEFAULT_CACHE_TTL_SECONDS = 1800  # 30 minutes
MIN_CACHE_TTL_SECONDS = 300
MAX_CACHE_TTL_SECONDS = 86400
HTTP_TIMEOUT_SECONDS = 10
MAX_ODDS_BYTES = 2 * 1024 * 1024  # 2 MB cap

_API_KEY_RE = re.compile(r"(apiKey=)[^&\s\"']+", re.IGNORECASE)

# Explicit mapping from The Odds API v4 full EPL club names to canonical football-data.co.uk names
ODDS_API_TEAM_MAP: dict[str, str] = {
    "afc bournemouth": "Bournemouth",
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "bournemouth": "Bournemouth",
    "brentford": "Brentford",
    "brighton and hove albion": "Brighton",
    "brighton & hove albion": "Brighton",
    "burnley": "Burnley",
    "cardiff city": "Cardiff",
    "chelsea": "Chelsea",
    "coventry city": "Coventry",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "huddersfield town": "Huddersfield",
    "hull city": "Hull",
    "ipswich town": "Ipswich",
    "leeds united": "Leeds",
    "leicester city": "Leicester",
    "liverpool": "Liverpool",
    "luton town": "Luton",
    "manchester city": "Man City",
    "manchester united": "Man United",
    "middlesbrough": "Middlesbrough",
    "newcastle united": "Newcastle",
    "norwich city": "Norwich",
    "nottingham forest": "Nott'm Forest",
    "queens park rangers": "QPR",
    "sheffield united": "Sheffield United",
    "southampton": "Southampton",
    "stoke city": "Stoke",
    "sunderland": "Sunderland",
    "sunderland afc": "Sunderland",
    "swansea city": "Swansea",
    "tottenham hotspur": "Tottenham",
    "watford": "Watford",
    "west bromwich albion": "West Brom",
    "west ham united": "West Ham",
    "wolverhampton wanderers": "Wolves",
}


def _sanitize_error(msg: str) -> str:
    """Scrub apiKey query parameter values from any diagnostic string before logging."""
    return _API_KEY_RE.sub(r"\1[REDACTED]", msg)


def _parse_regions(raw: str | None = None) -> str:
    val = raw if raw is not None else os.getenv("EPL_ODDS_REGIONS", DEFAULT_REGIONS)
    parts = [p.strip().lower() for p in val.split(",") if p.strip().lower() in ALLOWED_REGIONS]
    if not parts:
        return DEFAULT_REGIONS
    # Deduplicate preserving order
    return ",".join(dict.fromkeys(parts))


def _parse_ttl(raw: int | str | None = None) -> int:
    val = raw if raw is not None else os.getenv("EPL_ODDS_CACHE_TTL_SECONDS", str(DEFAULT_CACHE_TTL_SECONDS))
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        parsed = DEFAULT_CACHE_TTL_SECONDS
    return max(MIN_CACHE_TTL_SECONDS, min(MAX_CACHE_TTL_SECONDS, parsed))


def _valid_odd(val: Any) -> float | None:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isfinite(num) and 1.01 < num <= 1000.0:
        return num
    return None


def resolve_odds_api_team(raw_name: str, valid_teams: set[str]) -> str | None:
    """Map an upstream Odds API club name to a canonical model club name."""
    cleaned = raw_name.strip()
    if not cleaned:
        return None
    if cleaned in valid_teams:
        return cleaned

    lower_map = {t.lower(): t for t in valid_teams}
    low = cleaned.lower()
    if low in lower_map:
        return lower_map[low]

    mapped = ODDS_API_TEAM_MAP.get(low)
    if mapped and mapped in valid_teams:
        return mapped
    return None


def parse_odds_api_events(
    events: list[dict[str, Any]],
    valid_teams: set[str],
    cached_at_utc: str,
    cache_ttl_seconds: int,
) -> UpcomingFixturesResponse:
    """Parse raw The Odds API v4 EPL events into strict canonical UpcomingFixturesResponse."""
    fixtures: list[UpcomingFixture] = []
    bookmaker_titles: dict[str, str] = {}

    for ev in events:
        if not isinstance(ev, dict):
            continue
        raw_home = str(ev.get("home_team", "")).strip()
        raw_away = str(ev.get("away_team", "")).strip()
        commence_time = str(ev.get("commence_time", "")).strip()
        event_id = str(ev.get("id", "")).strip()

        home_canon = resolve_odds_api_team(raw_home, valid_teams)
        away_canon = resolve_odds_api_team(raw_away, valid_teams)
        if not home_canon or not away_canon or home_canon == away_canon or not commence_time:
            continue

        # Parse ISO date portion (YYYY-MM-DD)
        match_date = commence_time[:10]
        try:
            datetime.strptime(match_date, "%Y-%m-%d")
        except ValueError:
            continue

        firm_entries: list[BookmakerOddsEntry] = []
        h_list: list[float] = []
        d_list: list[float] = []
        a_list: list[float] = []
        over_list: list[float] = []
        under_list: list[float] = []

        for bm in ev.get("bookmakers", []) or []:
            if not isinstance(bm, dict):
                continue
            bm_key = str(bm.get("key", "")).strip().lower()
            bm_title = str(bm.get("title", bm_key)).strip()
            bm_updated = str(bm.get("last_update", "")).strip() or None
            if not bm_key:
                continue

            odds_1x2: OddsInput | None = None
            odds_ou: OverUnderOddsInput | None = None

            for mkt in bm.get("markets", []) or []:
                if not isinstance(mkt, dict):
                    continue
                mkt_key = str(mkt.get("key", "")).strip().lower()
                outcomes = mkt.get("outcomes", []) or []

                if mkt_key == "h2h":
                    p_h = p_d = p_a = None
                    for oc in outcomes:
                        if not isinstance(oc, dict):
                            continue
                        oc_name = str(oc.get("name", "")).strip().lower()
                        price = _valid_odd(oc.get("price"))
                        if price is None:
                            continue
                        if oc_name == raw_home.lower() or oc_name == home_canon.lower():
                            p_h = price
                        elif oc_name == raw_away.lower() or oc_name == away_canon.lower():
                            p_a = price
                        elif oc_name == "draw":
                            p_d = price
                    if p_h is not None and p_d is not None and p_a is not None:
                        odds_1x2 = OddsInput(H=round(p_h, 4), D=round(p_d, 4), A=round(p_a, 4))

                elif mkt_key == "totals":
                    p_over = p_under = None
                    for oc in outcomes:
                        if not isinstance(oc, dict):
                            continue
                        point_raw = oc.get("point")
                        try:
                            point = float(point_raw)  # type: ignore[arg-type]
                        except (TypeError, ValueError):
                            continue
                        if abs(point - 2.5) > 1e-6:
                            continue
                        oc_name = str(oc.get("name", "")).strip().lower()
                        price = _valid_odd(oc.get("price"))
                        if price is None:
                            continue
                        if oc_name == "over":
                            p_over = price
                        elif oc_name == "under":
                            p_under = price
                    if p_over is not None and p_under is not None:
                        odds_ou = OverUnderOddsInput(over=round(p_over, 4), under=round(p_under, 4))

            if odds_1x2 is None and odds_ou is None:
                continue

            if odds_1x2 is not None:
                h_list.append(odds_1x2.H)
                d_list.append(odds_1x2.D)
                a_list.append(odds_1x2.A)
            if odds_ou is not None:
                over_list.append(odds_ou.over)
                under_list.append(odds_ou.under)

            bookmaker_titles[bm_key] = bm_title
            firm_entries.append(
                BookmakerOddsEntry(
                    key=bm_key,
                    title=bm_title,
                    last_update=bm_updated,
                    odds_1x2=odds_1x2,
                    over_under_2_5_odds=odds_ou,
                )
            )

        # Sort individual firms alphabetically
        firm_entries.sort(key=lambda b: b.title.lower())

        # Synthesize Market Average as the first option when at least 1 firm has odds
        if firm_entries:
            avg_1x2 = (
                OddsInput(
                    H=round(sum(h_list) / len(h_list), 4),
                    D=round(sum(d_list) / len(d_list), 4),
                    A=round(sum(a_list) / len(a_list), 4),
                )
                if h_list
                else None
            )
            avg_ou = (
                OverUnderOddsInput(
                    over=round(sum(over_list) / len(over_list), 4),
                    under=round(sum(under_list) / len(under_list), 4),
                )
                if over_list
                else None
            )
            firm_entries.insert(
                0,
                BookmakerOddsEntry(
                    key="market_average",
                    title=f"Market Average ({len(firm_entries)} firms)",
                    last_update=cached_at_utc,
                    odds_1x2=avg_1x2,
                    over_under_2_5_odds=avg_ou,
                ),
            )

        fixtures.append(
            UpcomingFixture(
                id=event_id or f"{match_date}_{home_canon}_{away_canon}",
                commence_time=commence_time,
                match_date=match_date,
                home_team=home_canon,
                away_team=away_canon,
                bookmakers=firm_entries,
            )
        )

    fixtures.sort(key=lambda f: (f.commence_time, f.home_team))

    available_bms: list[BookmakerSummary] = []
    if fixtures and any(f.bookmakers for f in fixtures):
        available_bms.append(BookmakerSummary(key="market_average", title="Market Average"))
        for k, title in sorted(bookmaker_titles.items(), key=lambda kv: kv[1].lower()):
            available_bms.append(BookmakerSummary(key=k, title=title))

    msg = None if fixtures else "No upcoming Premier League fixtures are currently scheduled."
    return UpcomingFixturesResponse(
        available=True,
        message=msg,
        cached_at_utc=cached_at_utc,
        cache_ttl_seconds=cache_ttl_seconds,
        fixtures=fixtures,
        available_bookmakers=available_bms,
    )


class OddsApiClient:
    """Thread-safe, TTL-cached client for The Odds API v4."""

    def __init__(
        self,
        api_key: str | None = None,
        regions: str | None = None,
        cache_ttl_seconds: int | None = None,
    ) -> None:
        self._api_key = (
            api_key.strip() if api_key is not None else os.getenv("ODDS_API_KEY", "").strip()
        )
        self.regions = _parse_regions(regions)
        self.cache_ttl_seconds = _parse_ttl(cache_ttl_seconds)

        self._lock = threading.Lock()
        self._cached_response: UpcomingFixturesResponse | None = None
        self._cached_mono: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _fetch_upstream_json(self) -> list[dict[str, Any]]:
        params = {
            "apiKey": self._api_key,
            "regions": self.regions,
            "markets": "h2h,totals",
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        }
        resp = requests.get(
            ODDS_API_EPL_URL,
            params=params,
            timeout=HTTP_TIMEOUT_SECONDS,
            stream=True,
        )
        resp.raise_for_status()

        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > MAX_ODDS_BYTES:
                raise ValueError("Upstream odds response exceeded byte safety limit.")
            chunks.append(chunk)

        remaining = resp.headers.get("x-requests-remaining")
        if remaining is not None:
            logger.info("The Odds API refresh succeeded (credits remaining: %s).", remaining)

        data = json.loads(b"".join(chunks).decode("utf-8"))
        if not isinstance(data, list):
            raise ValueError("Unexpected upstream odds payload shape.")
        return data

    def get_upcoming_fixtures(self, valid_teams: set[str]) -> UpcomingFixturesResponse:
        """Return cached or freshly fetched upcoming EPL fixtures and multi-bookmaker odds."""
        if not self.is_configured:
            return UpcomingFixturesResponse(
                available=False,
                message=(
                    "Live upcoming fixtures & odds are not enabled on this server "
                    "(ODDS_API_KEY is not configured). Use Manual Fixture mode."
                ),
                cached_at_utc=None,
                cache_ttl_seconds=self.cache_ttl_seconds,
                fixtures=[],
                available_bookmakers=[],
            )

        now = time.monotonic()
        with self._lock:
            if (
                self._cached_response is not None
                and (now - self._cached_mono) < self.cache_ttl_seconds
            ):
                return self._cached_response

            try:
                raw_events = self._fetch_upstream_json()
                cached_at = datetime.now(timezone.utc).isoformat()
                parsed = parse_odds_api_events(
                    events=raw_events,
                    valid_teams=valid_teams,
                    cached_at_utc=cached_at,
                    cache_ttl_seconds=self.cache_ttl_seconds,
                )
                self._cached_response = parsed
                self._cached_mono = time.monotonic()
                return parsed
            except Exception as exc:
                safe_err = _sanitize_error(str(exc))
                logger.warning("Failed to refresh live odds from The Odds API: %s", safe_err)
                if self._cached_response is not None:
                    # Serve stale cache cleanly rather than dropping fixtures
                    return self._cached_response.model_copy(
                        update={
                            "message": "Showing recently cached odds (live refresh temporarily unavailable)."
                        }
                    )
                return UpcomingFixturesResponse(
                    available=False,
                    message="Live odds feed is temporarily unavailable. Use Manual Fixture mode.",
                    cached_at_utc=None,
                    cache_ttl_seconds=self.cache_ttl_seconds,
                    fixtures=[],
                    available_bookmakers=[],
                )
