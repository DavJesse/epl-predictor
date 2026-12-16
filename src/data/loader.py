"""Data ingestion, validation, caching, and chronological standardization."""

from __future__ import annotations

from io import StringIO
import os
from typing import Iterable

import pandas as pd
import requests

from src.config import (
    CLASS_LABELS,
    CORE_REQUIRED_COLUMNS,
    FOOTBALL_DATA_BASE_URL,
    HISTORICAL_SEASONS,
    HTTP_TIMEOUT_SECONDS,
    MAX_CSV_BYTES,
    RAW_DATA_DIR,
    RAW_DATA_PATH,
    SEASON_CODE_PATTERN,
    SEASONS_CACHE_DIR,
    get_current_season_code,
)


def _validate_season_code(season_id: str) -> str:
    """Validate that a season code strictly matches the 4-digit format (e.g., '2324')."""
    code = str(season_id).strip()
    if not SEASON_CODE_PATTERN.match(code):
        raise ValueError(f"Invalid season_id '{season_id}'. Expected 4 digits like '2324'.")
    return code


def _season_url(season_id: str) -> str:
    code = _validate_season_code(season_id)
    return f"{FOOTBALL_DATA_BASE_URL}/{code}/E0.csv"


def _fetch_csv_from_url(url: str, timeout: int = HTTP_TIMEOUT_SECONDS) -> pd.DataFrame:
    """Download a CSV over HTTPS with strict timeout and byte-size cap."""
    if not url.startswith("https://"):
        raise ValueError("Refusing to fetch non-HTTPS URL.")

    response = requests.get(url, timeout=timeout, stream=True)
    response.raise_for_status()

    chunks: list[bytes] = []
    total_bytes = 0
    for chunk in response.iter_content(chunk_size=65536):
        total_bytes += len(chunk)
        if total_bytes > MAX_CSV_BYTES:
            raise ValueError(f"Response from {url} exceeded {MAX_CSV_BYTES} byte limit.")
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    # football-data.co.uk occasionally includes a UTF-8 BOM or latin-1 characters
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    return pd.read_csv(StringIO(text))


def _parse_dates(series: pd.Series) -> pd.Series:
    """Robustly parse football-data.co.uk dates across both dd/mm/yy and dd/mm/yyyy."""
    parsed = pd.to_datetime(series, dayfirst=True, format="mixed", errors="coerce")
    return parsed


def standardize_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, validate, deduplicate, chronologically sort, and assign match_id."""
    if df.empty:
        return df.copy()

    out = df.copy()

    # Validate required columns exist
    missing = [c for c in CORE_REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")

    # Strip whitespace in team names and results
    out["HomeTeam"] = out["HomeTeam"].astype(str).str.strip()
    out["AwayTeam"] = out["AwayTeam"].astype(str).str.strip()
    out["FTR"] = out["FTR"].astype(str).str.strip()

    # Parse dates and numeric scores; drop unplayed or malformed rows
    out["Date"] = _parse_dates(out["Date"])
    out["FTHG"] = pd.to_numeric(out["FTHG"], errors="coerce")
    out["FTAG"] = pd.to_numeric(out["FTAG"], errors="coerce")

    out = out.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    out = out[out["FTR"].isin(CLASS_LABELS)].copy()
    out["FTHG"] = out["FTHG"].astype(int)
    out["FTAG"] = out["FTAG"].astype(int)

    # Standardize season_id as a 4-digit string (derive from Date if missing)
    if "season_id" not in out.columns:
        out["season_id"] = out["Date"].apply(lambda d: get_current_season_code(d.date()))
    else:
        out["season_id"] = (
            out["season_id"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(4)
        )

    # Ensure Time column exists for deterministic intra-day sorting (pre-2019 CSVs omit Time)
    if "Time" not in out.columns:
        out["Time"] = ""
    else:
        out["Time"] = out["Time"].fillna("").astype(str).str.strip()

    # Deduplicate same fixture (keep last so newer live refreshes win)
    out = out.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="last")

    # Strict chronological sort with deterministic tie-breaker
    out = out.sort_values(
        by=["Date", "Time", "HomeTeam", "AwayTeam"],
        ascending=True,
        kind="mergesort",
    ).reset_index(drop=True)

    out["match_id"] = out.index.astype(int)
    return out


def download_season(season_id: str, cache_dir: str = SEASONS_CACHE_DIR) -> pd.DataFrame:
    """Download a single season CSV and save it to the per-season cache."""
    code = _validate_season_code(season_id)
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"E0_{code}.csv")

    url = _season_url(code)
    df = _fetch_csv_from_url(url)
    df["season_id"] = code
    df.to_csv(cache_path, index=False)
    return df


def download_data(
    seasons: Iterable[str] | None = None,
    include_live: bool = True,
    save_path: str = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Download historical EPL seasons (with cache fallback) and write combined raw CSV."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(SEASONS_CACHE_DIR, exist_ok=True)

    target_seasons = [_validate_season_code(s) for s in (seasons or HISTORICAL_SEASONS)]
    if include_live:
        current_code = get_current_season_code()
        if current_code not in target_seasons:
            target_seasons.append(current_code)

    print(f"Downloading {len(target_seasons)} EPL seasons ({target_seasons[0]} -> {target_seasons[-1]})...")
    frames: list[pd.DataFrame] = []

    for code in target_seasons:
        cache_path = os.path.join(SEASONS_CACHE_DIR, f"E0_{code}.csv")
        try:
            df = download_season(code)
            print(f"   [OK] Season {code}: {len(df)} rows")
            frames.append(df)
        except Exception as exc:
            if os.path.exists(cache_path):
                print(f"   [CACHE] Season {code} download failed ({exc}); using cached file.")
                cached_df = pd.read_csv(cache_path)
                cached_df["season_id"] = code
                frames.append(cached_df)
            else:
                print(f"   [SKIP] Season {code} unavailable: {exc}")

    # Fallback: preserve existing combined raw CSV if offline and no seasons fetched
    if not frames and os.path.exists(save_path):
        print(f"No new seasons fetched; retaining existing local dataset at {save_path}.")
        return load_raw_data(save_path)

    if not frames:
        raise RuntimeError("No EPL match data could be downloaded or loaded from cache.")

    combined = standardize_matches(pd.concat(frames, ignore_index=True))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    combined.to_csv(save_path, index=False)
    print(f"\nSaved {len(combined)} standardized matches ({combined['season_id'].nunique()} seasons) to {save_path}")
    return combined


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load and standardize the local historical match dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw data file not found at {path}. Run `python main.py download` first."
        )
    raw = pd.read_csv(path, low_memory=False)
    return standardize_matches(raw)


def fetch_live_season(season_id: str | None = None) -> pd.DataFrame:
    """Fetch the latest live season CSV from football-data.co.uk, returning empty DataFrame on failure."""
    code = _validate_season_code(season_id or get_current_season_code())
    try:
        df = download_season(code)
        return standardize_matches(df)
    except Exception as exc:
        print(f"Warning: Could not fetch live season {code} ({exc}). Using local data only.")
        return pd.DataFrame()


def load_all_matches(
    include_live: bool = False,
    live_season_id: str | None = None,
    raw_path: str = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Load local historical matches and optionally merge the latest live season."""
    hist = load_raw_data(raw_path)
    if not include_live:
        return hist

    live = fetch_live_season(live_season_id)
    if live.empty:
        return hist

    return standardize_matches(pd.concat([hist, live], ignore_index=True))


if __name__ == "__main__":
    download_data()
