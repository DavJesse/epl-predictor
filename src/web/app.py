"""FastAPI application factory for the read-only EPL Match Predictor showcase."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse

from src.config import PROJECT_ROOT
from src.web.odds_client import OddsApiClient
from src.web.schemas import (
    BenchmarksResponse,
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TeamsResponse,
    UpcomingFixturesResponse,
)
from src.web.security import (
    SecurityMiddleware,
    SlidingWindowRateLimiter,
    parse_allowed_hosts,
    parse_allowed_origins,
)
from src.web.service import PredictorService

logger = logging.getLogger("epl_predictor.web")

DEFAULT_FRONTEND_DIST = os.path.join(PROJECT_ROOT, "frontend", "dist")


def _safe_resolve_static_file(dist_dir: str, relative_path: str) -> str | None:
    """Resolve a static file strictly within dist_dir, preventing directory traversal."""
    dist_real = os.path.realpath(dist_dir)
    if not os.path.isdir(dist_real):
        return None
    cleaned = relative_path.lstrip("/")
    if not cleaned:
        return None
    candidate = os.path.realpath(os.path.join(dist_real, cleaned))
    if not candidate.startswith(dist_real + os.sep):
        return None
    return candidate if os.path.isfile(candidate) else None


def create_app(
    service: PredictorService | None = None,
    odds_client: OddsApiClient | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    frontend_dist_dir: str = DEFAULT_FRONTEND_DIST,
    allowed_origins: list[str] | None = None,
    allowed_hosts: list[str] | None = None,
) -> FastAPI:
    """Build and configure the hardened read-only FastAPI application."""
    enable_docs = os.getenv("EPL_ENABLE_DOCS", "false").lower() == "true"

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if getattr(app_instance.state, "predictor_service", None) is None:
            app_instance.state.predictor_service = service or PredictorService()
        if getattr(app_instance.state, "odds_client", None) is None:
            app_instance.state.odds_client = odds_client or OddsApiClient()
        yield

    app = FastAPI(
        title="EPL Match Predictor API",
        version="2.0.0",
        description=(
            "Read-only probabilistic English Premier League (EPL) match forecasting API powered by "
            "a calibrated Dixon-Coles + Regularized Logistic Regression + Regularized XGBoost ensemble."
        ),
        docs_url="/api/docs" if enable_docs else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if enable_docs else None,
        lifespan=lifespan,
    )

    if service is not None:
        app.state.predictor_service = service
    app.state.odds_client = odds_client or OddsApiClient()

    # Middleware stack (applied outermost-first in Starlette)
    app.add_middleware(
        SecurityMiddleware,
        rate_limiter=rate_limiter or SlidingWindowRateLimiter(),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins if allowed_origins is not None else parse_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=allowed_hosts if allowed_hosts is not None else parse_allowed_hosts(),
    )

    def _get_service(request: Request) -> PredictorService:
        svc = getattr(request.app.state, "predictor_service", None)
        if svc is None:
            raise HTTPException(status_code=503, detail="Prediction model is not initialized.")
        return svc

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while serving %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred."},
        )

    @app.get(
        "/api/health",
        response_model=HealthResponse,
        responses={429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["System"],
        summary="Check service, dataset, and model readiness",
    )
    def get_health(request: Request) -> HealthResponse:
        return _get_service(request).get_health()

    @app.get(
        "/api/teams",
        response_model=TeamsResponse,
        responses={429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["Teams"],
        summary="List canonical active and historical EPL clubs with current Elo and form snapshots",
    )
    def get_teams(request: Request) -> TeamsResponse:
        return _get_service(request).get_teams()

    @app.post(
        "/api/predict",
        response_model=PredictResponse,
        responses={
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["Forecast"],
        summary="Predict calibrated 1X2 probabilities, Dixon-Coles scorelines, and optional EV/Kelly sizing",
    )
    def post_predict(payload: PredictRequest, request: Request) -> PredictResponse:
        svc = _get_service(request)
        try:
            return svc.predict(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(
        "/api/benchmarks",
        response_model=BenchmarksResponse,
        responses={429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["Benchmarks"],
        summary="Retrieve walk-forward backtest benchmarks and learned ensemble parameters",
    )
    def get_benchmarks(request: Request) -> BenchmarksResponse:
        return _get_service(request).get_benchmarks()

    @app.get(
        "/api/upcoming-fixtures",
        response_model=UpcomingFixturesResponse,
        responses={429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["Fixtures"],
        summary="List upcoming EPL gameweek fixtures with cached multi-bookmaker 1X2 and Over/Under 2.5 odds",
    )
    def get_upcoming_fixtures(request: Request) -> UpcomingFixturesResponse:
        svc = _get_service(request)
        client: OddsApiClient = getattr(request.app.state, "odds_client", OddsApiClient())
        return client.get_upcoming_fixtures(svc.all_teams)

    # Serve compiled React SPA in single-service production mode (strictly sandboxed inside dist_dir)
    if os.path.isdir(frontend_dist_dir):
        index_html = os.path.realpath(os.path.join(frontend_dist_dir, "index.html"))

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path == "api":
                raise HTTPException(status_code=404, detail="Endpoint not found.")
            resolved = _safe_resolve_static_file(frontend_dist_dir, full_path)
            if resolved is not None:
                return FileResponse(resolved)
            if os.path.isfile(index_html):
                return FileResponse(index_html)
            raise HTTPException(status_code=404, detail="Frontend build not found.")

    return app


app = create_app()
