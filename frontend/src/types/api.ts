export type OutcomeKey = 'H' | 'D' | 'A';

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

export interface PredictRequest {
  home_team: string;
  away_team: string;
  match_date?: string | null;
  odds?: OddsInput | null;
  ev_threshold?: number;
  kelly_fraction?: number;
}

export interface OutcomeProbs {
  H: number;
  D: number;
  A: number;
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
  top_scorelines: ScorelineProb[];
  scoreline_matrix: number[][];
}

export interface EvOutcomeRow {
  outcome: OutcomeKey;
  decimal_odds: number;
  model_prob: number;
  market_prob: number;
  edge: number;
  ev: number;
  suggested_stake: number;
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
}
