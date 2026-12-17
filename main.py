"""Unified CLI entry point for the EPL Match Predictor pipeline."""

from __future__ import annotations

import argparse
import os
import sys

from src.config import PROJECT_ROOT
from src.data.loader import download_data
from src.features.build_features import build_and_save_features
from src.models.train_ensemble import run_walk_forward_backtest, train_and_save_ensemble
from src.predict import _interactive_cli, predict_match


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epl-predictor",
        description="EPL Match Outcome Predictor — leak-free Elo/EWMA + Dixon-Coles calibrated ensemble.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # download
    p_dl = sub.add_parser("download", help="Download historical and live EPL CSVs from football-data.co.uk.")
    p_dl.add_argument("--seasons", nargs="+", default=None, help="Specific 4-digit season codes (e.g. 1920 2021).")
    p_dl.add_argument("--no-live", action="store_true", help="Skip downloading the current live season.")

    # features
    sub.add_parser("features", help="Build leak-free Elo, EWMA, venue-split, and context features.")

    # backtest
    p_bt = sub.add_parser("backtest", help="Run strictly chronological walk-forward backtest vs market odds.")
    p_bt.add_argument("--min-train-seasons", type=int, default=2, help="Minimum seasons before first eval fold.")
    p_bt.add_argument("--max-eval-seasons", type=int, default=4, help="Maximum recent seasons to evaluate.")

    # train
    sub.add_parser("train", help="Run walk-forward calibration and save final production ensemble (pure JSON).")

    # predict
    p_pred = sub.add_parser("predict", help="Predict an upcoming EPL fixture.")
    p_pred.add_argument("--home", type=str, default=None, help="Home team name.")
    p_pred.add_argument("--away", type=str, default=None, help="Away team name.")
    p_pred.add_argument("--odds-home", type=float, default=None, help="Bookmaker decimal odds for Home Win.")
    p_pred.add_argument("--odds-draw", type=float, default=None, help="Bookmaker decimal odds for Draw.")
    p_pred.add_argument("--odds-away", type=float, default=None, help="Bookmaker decimal odds for Away Win.")
    p_pred.add_argument("--odds-over", type=float, default=None, help="Bookmaker decimal odds for Over 2.5 Goals.")
    p_pred.add_argument("--odds-under", type=float, default=None, help="Bookmaker decimal odds for Under 2.5 Goals.")
    p_pred.add_argument("--odds-btts-yes", type=float, default=None, help="Bookmaker decimal odds for BTTS Yes.")
    p_pred.add_argument("--odds-btts-no", type=float, default=None, help="Bookmaker decimal odds for BTTS No.")
    p_pred.add_argument("--date", type=str, default=None, help="Optional match date (YYYY-MM-DD).")
    p_pred.add_argument("--offline", action="store_true", help="Use cached local history only without web fetch.")

    # serve
    p_srv = sub.add_parser("serve", help="Start the read-only FastAPI web server (binds 127.0.0.1 by default).")
    p_srv.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default 8000).")
    p_srv.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload for local development.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        download_data(seasons=args.seasons, include_live=not args.no_live)
    elif args.command == "features":
        build_and_save_features()
    elif args.command == "backtest":
        run_walk_forward_backtest(
            min_train_seasons=args.min_train_seasons,
            max_eval_seasons=args.max_eval_seasons,
            verbose=True,
        )
    elif args.command == "train":
        train_and_save_ensemble(verbose=True)
    elif args.command == "predict":
        if args.home and args.away:
            result = predict_match(
                home_team_input=args.home,
                away_team_input=args.away,
                odds_home=args.odds_home,
                odds_draw=args.odds_draw,
                odds_away=args.odds_away,
                odds_over=args.odds_over,
                odds_under=args.odds_under,
                odds_btts_yes=args.odds_btts_yes,
                odds_btts_no=args.odds_btts_no,
                offline=args.offline,
                match_date=args.date,
            )
            return 0 if result is not None else 1
        _interactive_cli()
    elif args.command == "serve":
        import uvicorn

        dotenv_path = os.path.join(PROJECT_ROOT, ".env")
        uvicorn.run(
            "src.web.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            env_file=dotenv_path if os.path.isfile(dotenv_path) else None,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
