"""Security middleware, strict header enforcement, method allow-listing, and rate limiting.

TODO(security): This showcase release is strictly read-only with no user accounts, cookies,
or persistent mutations. Before adding multi-user features or write endpoints in the future,
implement:
  1. OAuth 2.0 / OIDC authentication + MFA for privileged accounts.
  2. Server-side session cookies hardened with __Host- prefix, HttpOnly, Secure, SameSite=Strict.
  3. Synchronizer-token CSRF protection on all state-changing routes.
  4. Role-Based Access Control (RBAC) enforcing per-user resource ownership.
  5. TLS 1.2+ termination at the production reverse proxy / ingress layer.
"""

from __future__ import annotations

from collections import defaultdict, deque
import os
import threading
import time
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

ALLOWED_HTTP_METHODS = frozenset({"GET", "POST", "HEAD", "OPTIONS"})

DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]

DEFAULT_ALLOWED_HOSTS = [
    "127.0.0.1",
    "localhost",
]

# Strict CSP: blocks all inline scripts, eval, external fonts/assets, and injected <style> tags.
# style-src-attr 'unsafe-inline' is narrowly permitted ONLY for element style attributes used by
# React/Recharts dynamic chart sizing and probability bar widths.
STRICT_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "style-src-elem 'self'; "
    "style-src-attr 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)


def parse_allowed_origins(raw: str | None = None) -> list[str]:
    """Parse comma-separated CORS origins from env, strictly forbidding wildcard '*'."""
    value = raw if raw is not None else os.getenv("EPL_ALLOWED_ORIGINS", "")
    origins = (
        [o.strip().rstrip("/") for o in value.split(",") if o.strip() and o.strip() != "*"]
        if value.strip()
        else list(DEFAULT_ALLOWED_ORIGINS)
    )
    render_host = os.getenv("RENDER_EXTERNAL_HOSTNAME", "").strip()
    if raw is None and render_host and render_host != "*":
        render_origin = f"https://{render_host}"
        if render_origin not in origins:
            origins.append(render_origin)
    return origins or list(DEFAULT_ALLOWED_ORIGINS)


def parse_allowed_hosts(raw: str | None = None) -> list[str]:
    """Parse comma-separated trusted hosts from env, strictly forbidding wildcard '*'."""
    value = raw if raw is not None else os.getenv("EPL_ALLOWED_HOSTS", "")
    hosts = (
        [h.strip() for h in value.split(",") if h.strip() and h.strip() != "*"]
        if value.strip()
        else list(DEFAULT_ALLOWED_HOSTS)
    )
    render_host = os.getenv("RENDER_EXTERNAL_HOSTNAME", "").strip()
    if raw is None and render_host and render_host != "*" and render_host not in hosts:
        hosts.append(render_host)
    return hosts or list(DEFAULT_ALLOWED_HOSTS)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(
        self,
        predict_limit: int = 60,
        read_limit: int = 120,
        window_seconds: int = 60,
    ) -> None:
        self.predict_limit = int(predict_limit)
        self.read_limit = int(read_limit)
        self.window_seconds = int(window_seconds)
        self._buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_ip: str, bucket: str, limit: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = (client_ip, bucket)
        with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


class SecurityMiddleware(BaseHTTPMiddleware):
    """Enforces method allow-list, rate limits, and hardened HTTP security headers."""

    def __init__(
        self,
        app,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        trust_proxy_headers: bool | None = None,
        force_hsts: bool | None = None,
    ) -> None:
        super().__init__(app)
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()
        self.trust_proxy_headers = (
            trust_proxy_headers
            if trust_proxy_headers is not None
            else os.getenv("EPL_TRUST_PROXY_HEADERS", "false").lower() == "true"
        )
        self.force_hsts = (
            force_hsts
            if force_hsts is not None
            else os.getenv("EPL_HTTPS", "false").lower() == "true"
        )

    def _client_ip(self, request: Request) -> str:
        if self.trust_proxy_headers:
            xff = request.headers.get("x-forwarded-for", "")
            if xff:
                first_ip = xff.split(",")[0].strip()
                if first_ip:
                    return first_ip
        return request.client.host if request.client else "unknown"

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # 1. Strict HTTP method allow-list
        if request.method.upper() not in ALLOWED_HTTP_METHODS:
            response: Response = JSONResponse(
                status_code=405,
                content={"detail": "Method not allowed."},
            )
            self._apply_headers(request, response)
            return response

        # 2. Sliding-window rate limiting on /api/* endpoints
        path = request.url.path
        if path.startswith("/api/"):
            client_ip = self._client_ip(request)
            if path == "/api/predict" and request.method.upper() == "POST":
                allowed, retry_after = self.rate_limiter.check(
                    client_ip, "predict", self.rate_limiter.predict_limit
                )
            else:
                allowed, retry_after = self.rate_limiter.check(
                    client_ip, "read", self.rate_limiter.read_limit
                )
            if not allowed:
                response = JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                    headers={"Retry-After": str(retry_after)},
                )
                self._apply_headers(request, response)
                return response

        response = await call_next(request)
        self._apply_headers(request, response)
        return response

    def _apply_headers(self, request: Request, response: Response) -> None:
        response.headers["Content-Security-Policy"] = STRICT_CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"

        proto = request.headers.get("x-forwarded-proto", "").lower() if self.trust_proxy_headers else ""
        if self.force_hsts or proto == "https" or request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
