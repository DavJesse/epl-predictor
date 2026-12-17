export type OutcomeKey = 'H' | 'D' | 'A';
export type AnyOutcomeKey = 'H' | 'D' | 'A' | 'over' | 'under' | 'yes' | 'no';
export type MarketKey = 'match_result_1x2' | 'over_under_2_5' | 'btts';
export type RiskTier = 'LOW' | 'MODERATE' | 'HIGH';

export interface HealthResponse {
  status: 'ok';
  n_matches: number;
  seasons_covered: string[];
  latest_match_date: string;
  trained_at_utc: string;
  active_season: string;
  active_team_count: number;
}

export interface TeamSnapshot {
  name: string;
  elo: number;
  points_short: number;
  points_long: number;
  goals_for_short: number;
  goals_ag_short: number;
  sot_for_long: number;
  sot_ag_long: number;
  games_played_season: number;
  is_promoted: boolean;
  is_active: boolean;
}

export interface TeamsResponse {
  active_season: string;
  active_teams: TeamSnapshot[];
  historical_teams: TeamSnapshot[];
}

export interface OddsInput {
  H: number;
  D: number;
  A: number;
}

export interface OverUnderOddsInput {
  over: number;
  under: number;
}

export interface BttsOddsInput {
  yes: number;
  no: number;
}

export interface PredictRequest {
  home_team: string;
  away_team: string;
  match_date?: string | null;
  odds?: OddsInput | null;
  over_under_2_5_odds?: OverUnderOddsInput | null;
  btts_odds?: BttsOddsInput | null;
  ev_threshold?: number;
  kelly_fraction?: number;
}

export interface OutcomeProbs {
  H: number;
  D: number;
  A: number;
}

export interface OverUnderMarketForecast {
  probs: {
    over: number;
    under: number;
  };
  fair_odds: {
    over: number;
    under: number;
  };
}

export interface BttsMarketForecast {
  probs: {
    yes: number;
    no: number;
  };
  fair_odds: {
    yes: number;
    no: number;
  };
}

export interface ScorelineProb {
  home_goals: number;
  away_goals: number;
  prob: number;
}

export interface ForecastPayload {
  probs: OutcomeProbs;
  fair_odds: OutcomeProbs;
  components: {
    dixon_coles: OutcomeProbs;
    logistic_regression: OutcomeProbs;
    xgboost: OutcomeProbs;
  };
  expected_home_goals: number;
  expected_away_goals: number;
  over_2_5: number;
  btts: number;
  over_under_2_5: OverUnderMarketForecast;
  btts_market: BttsMarketForecast;
  top_scorelines: ScorelineProb[];
  scoreline_matrix: number[][];
}

export interface MarketEvRow {
  outcome: AnyOutcomeKey;
  decimal_odds: number;
  model_prob: number;
  market_prob: number;
  edge: number;
  ev: number;
  suggested_stake: number;
  adjusted_stake: number;
  loss_prob: number;
  return_std_dev: number;
  risk_tier: RiskTier;
}

export interface MarketEvAnalysis {
  market: MarketKey;
  ev_threshold: number;
  kelly_fraction: number;
  max_stake_cap: number;
  overround: number;
  rows: MarketEvRow[];
  signal: 'VALUE' | 'PASS';
  recommended_outcome: AnyOutcomeKey | null;
  recommended_ev: number | null;
  recommended_stake: number | null;
  recommended_adjusted_stake: number | null;
}

export interface MarketEvBundle {
  match_result_1x2: MarketEvAnalysis | null;
  over_under_2_5: MarketEvAnalysis | null;
  btts: MarketEvAnalysis | null;
  total_match_stake_cap: number;
  combined_raw_stake: number;
  combined_capped_stake: number;
  recommended_markets: MarketKey[];
  correlation_notice: string | null;
}

export interface EvOutcomeRow {
  outcome: OutcomeKey;
  decimal_odds: number;
  model_prob: number;
  market_prob: number;
  edge: number;
  ev: number;
  suggested_stake: number;
  adjusted_stake: number;
  loss_prob: number;
  return_std_dev: number;
  risk_tier: RiskTier;
}

export interface EvAnalysis {
  ev_threshold: number;
  kelly_fraction: number;
  max_stake_cap: number;
  overround: number;
  rows: EvOutcomeRow[];
  signal: 'VALUE' | 'PASS';
  recommended_outcome: OutcomeKey | null;
  recommended_ev: number | null;
  recommended_stake: number | null;
  recommended_adjusted_stake: number | null;
}

export interface PredictResponse {
  matchup: {
    home_team: string;
    away_team: string;
    season_id: string;
    match_date: string;
    days_rest_home: number;
    days_rest_away: number;
  };
  summaries: {
    home: TeamSnapshot;
    away: TeamSnapshot;
  };
  forecast: ForecastPayload;
  ev_analysis: EvAnalysis | null;
  market_ev: MarketEvBundle | null;
}

export interface BenchmarkMetrics {
  name: string;
  n_matches: number;
  accuracy: number;
  log_loss: number;
  rps: number;
  brier: number;
  ece: number;
  mean_pred_draw_prob: number;
  actual_draw_rate: number;
}

export interface BinaryBenchmarkMetrics {
  name: string;
  n_matches: number;
  accuracy: number;
  log_loss: number;
  brier: number;
  ece: number;
  mean_pred_prob: number;
  actual_rate: number;
}

export interface GoalMarketBenchmarks {
  over_under_2_5: {
    dixon_coles: BinaryBenchmarkMetrics;
    market_benchmarks: BinaryBenchmarkMetrics[];
  };
  btts: {
    dixon_coles: BinaryBenchmarkMetrics;
  };
}

export interface BenchmarksResponse {
  trained_at_utc: string;
  n_train_matches: number;
  seasons_covered: string[];
  latest_match_date: string;
  feature_count: number;
  blend_weights: {
    dixon_coles: number;
    logistic_regression: number;
    xgboost: number;
    temperature: number;
  };
  ensemble: BenchmarkMetrics;
  market_benchmarks: BenchmarkMetrics[];
  goal_market_benchmarks: GoalMarketBenchmarks | null;
}

export interface BookmakerSummary {
  key: string;
  title: string;
}

export interface BookmakerOddsEntry {
  key: string;
  title: string;
  last_update: string | null;
  odds_1x2: OddsInput | null;
  over_under_2_5_odds: OverUnderOddsInput | null;
}

export interface UpcomingFixture {
  id: string;
  commence_time: string;
  match_date: string;
  home_team: string;
  away_team: string;
  bookmakers: BookmakerOddsEntry[];
}

export interface UpcomingFixturesResponse {
  available: boolean;
  message: string | null;
  cached_at_utc: string | null;
  cache_ttl_seconds: number;
  fixtures: UpcomingFixture[];
  available_bookmakers: BookmakerSummary[];
}
