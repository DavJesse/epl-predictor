# EPL Match Predictor

Probabilistic English Premier League (EPL) match outcome and scoreline predictor built with leak-free Elo + underlying match-stat EWMAs and a calibrated 3-model ensemble (**Dixon-Coles Poisson + Regularized Multinomial Logistic Regression + Regularized XGBoost**).

## Key Design Principles

* **Zero Target Leakage:** All ratings and rolling EWMAs are updated strictly *after* extracting pre-match features in chronological order.
* **Zero Train/Serve Skew:** Both batch training (`compute_features`) and live fixture prediction (`extract_upcoming_match_features`) execute the same `TeamStateTracker` pipeline in [src/features/build_features.py](src/features/build_features.py).
* **No Odds Features:** Bookmaker odds are excluded from model inputs and used strictly as an evaluation benchmark (`AvgH/AvgD/AvgA`, `PSH/PSD/PSA`) and for post-prediction Expected Value (EV) analysis.
* **Pure-JSON Model Persistence:** The production ensemble (`models_registry/ensemble_bundle.json`, `models_registry/outcome_model_xgb.json`, `models_registry/feature_schema.json`) is stored strictly as JSON with explicit feature schema validation—no pickle deserialization.
* **Walk-Forward Evaluation:** Evaluated strictly chronologically across expanding season folds using **Ranked Probability Score (RPS)**, **Multi-class Log-Loss**, **Brier Score**, **ECE**, and de-vigged bookmaker odds.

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

### Legacy vs. Upgraded Pipeline (2023/24 Holdout — 380 Matches, 5-Season Dataset)

| Model / Benchmark | Accuracy ↑ | Log-Loss ↓ | RPS ↓ |
|---|---:|---:|---:|
| Naive Prior (Always Home) | 46.05% | 1.0544 | 0.2340 |
| Legacy Random Forest (6 features) | 42.63% | 1.1108 | 0.2407 |
| Legacy XGBoost (6 features) | 52.63% | 1.0023 | 0.2131 |
| **Calibrated Ensemble (26 features + Dixon-Coles)** | **60.00%** | **0.9218** | **0.1865** |
| Pinnacle Opening Odds (Benchmark) | 58.68% | 0.9085 | 0.1836 |

## Usage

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
python main.py predict --home "Arsenal" --away "Man United" --odds-home 1.60 --odds-draw 4.10 --odds-away 5.50

# Offline mode (uses cached local history without fetching live CSV)
python main.py predict --home "Arsenal" --away "Man United" --offline
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
