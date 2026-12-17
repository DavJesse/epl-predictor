# EPL Match Predictor

Probabilistic English Premier League (EPL) match outcome and scoreline predictor built with leak-free Elo + underlying match-stat EWMAs, a calibrated 3-model ensemble (**Dixon-Coles Poisson + Regularized Multinomial Logistic Regression + Regularized XGBoost**), a read-only **FastAPI** API, and a **React + TypeScript + Tailwind + Recharts** web dashboard.

## Key Design Principles

* **Zero Target Leakage:** All ratings and rolling EWMAs are updated strictly *after* extracting pre-match features in chronological order.
* **Zero Train/Serve Skew:** Batch training (`compute_features`), CLI inference (`extract_upcoming_match_features`), and the FastAPI in-memory service (`PredictorService`) execute the same `TeamStateTracker` logic.
* **No Odds Features:** Bookmaker odds are excluded from model inputs and used strictly as an evaluation benchmark (`AvgH/AvgD/AvgA`, `PSH/PSD/PSA`) and for post-prediction Expected Value (EV) analysis.
* **Pure-JSON Model Persistence:** The production ensemble (`models_registry/ensemble_bundle.json`, `models_registry/outcome_model_xgb.json`, `models_registry/feature_schema.json`) is stored strictly as JSON with explicit feature schema validation—no pickle deserialization.
* **Read-Only Public Showcase Security:** Strict CSP (self-hosted fonts & bundled assets, zero `unsafe-inline`), `TrustedHostMiddleware`, explicit CORS allow-lists, per-IP sliding-window rate limiting, method allow-listing (`GET`/`POST`), and optional TTL-cached live odds fetching (never per-request).

## Walk-Forward Benchmarks (Zero Odds Features)

### Current Production Model (`2014/15–2026/27`, 4,710 Matches)

Strictly chronological 4-season walk-forward aggregate (`2023/24–2026/27`, **1,290 matches** through `2026-12-14`):

| Model / Benchmark | N | Accuracy ↑ | Log-Loss ↓ | RPS ↓ | Brier ↓ | ECE ↓ | Mean Draw Prob |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Calibrated Ensemble** | 1,290 | **52.79%** | **0.9844** | **0.1998** | **0.5868** | **0.0270** | 22.6% |
| Market Avg Opening (`AvgH/D/A`) | 1,290 | 53.26% | 0.9740 | 0.1970 | 0.5802 | 0.0235 | 23.5% |
| Bet365 Opening (`B365H/D/A`) | 1,290 | 53.10% | 0.9749 | 0.1972 | 0.5805 | 0.0233 | 23.5% |
| Market Avg Closing (`AvgCH/D/A`) | 1,290 | 54.03% | 0.9693 | 0.1955 | 0.5765 | 0.0190 | 23.7% |

*(Actual draw rate across the 1,290-match holdout window: 25.1%.)*

## CLI Usage

Activate the virtual environment first:

```bash
source venv/bin/activate
```

Then run pipeline commands via `main.py`:

```bash
# 1. Download historical + live EPL seasons (2014/15 -> current) from football-data.co.uk
python main.py download

# 2. Engineer leak-free Elo, EWMA, venue-split, and schedule features
python main.py features

# 3. Run strictly chronological walk-forward backtest against market odds
python main.py backtest

# 4. Calibrate and save the production ensemble (pure JSON)
python main.py train

# 5. Predict an upcoming fixture (optionally supply decimal odds for EV & 1/4-Kelly sizing)
python main.py predict --home "Arsenal" --away "Man United" --odds-home 1.37 --odds-draw 5.60 --odds-away 7.60
```

## Web Interface & API

### Local Development (Two Terminals)
```bash
# Optional: copy .env.example to .env and add ODDS_API_KEY for live upcoming fixtures & odds
cp .env.example .env

# Terminal 1: FastAPI backend on http://127.0.0.1:8000 (auto-loads .env if present)
source venv/bin/activate
python main.py serve

# Terminal 2: React + Vite dev server on http://127.0.0.1:5173 (proxies /api -> 8000)
cd frontend
npm install
npm run dev
```

### Single-Service Production Build
```bash
cd frontend && npm run build && cd ..
python main.py serve   # Serves both /api/* and frontend/dist on http://127.0.0.1:8000
```

### OpenAPI / Swagger Specification (`docs/api.yml`)
The canonical OpenAPI 3.0.3 contract lives in [docs/api.yml](docs/api.yml) and is verified against drift by `tests/test_api.py`. Regenerate after any schema change:
```bash
python scripts/export_openapi.py
```

### Production Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `EPL_ALLOWED_ORIGINS` | `http://127.0.0.1:5173,...` | Comma-separated CORS allow-list (wildcards ignored) |
| `EPL_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Comma-separated trusted `Host` header allow-list |
| `EPL_TRUST_PROXY_HEADERS` | `false` | Set `true` behind a trusted reverse proxy (`X-Forwarded-For` / `X-Forwarded-Proto`) |
| `EPL_HTTPS` | `false` | Set `true` to emit `Strict-Transport-Security` |
| `EPL_ENABLE_DOCS` | `false` | Set `true` to expose interactive Swagger UI at `/api/docs` |
| `ODDS_API_KEY` | *(unset)* | Optional [The Odds API v4](https://the-odds-api.com/) key enabling upcoming gameweek fixture selection and multi-bookmaker odds auto-fill (`GET /api/upcoming-fixtures`) |
| `EPL_ODDS_REGIONS` | `uk,eu` | Comma-separated bookmaker regions (`uk`, `eu`, `us`, `au`) for The Odds API |
| `EPL_ODDS_CACHE_TTL_SECONDS` | `1800` | Server-side TTL cache duration in seconds (`300`–`86400`) protecting API quota |

### Docker Deployment
```bash
docker build -t epl-predictor .
docker run -p 8000:8000 \
  -e EPL_ALLOWED_HOSTS="yourdomain.com,localhost" \
  -e EPL_ALLOWED_ORIGINS="https://yourdomain.com" \
  -e EPL_TRUST_PROXY_HEADERS="true" \
  -e EPL_HTTPS="true" \
  epl-predictor
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
