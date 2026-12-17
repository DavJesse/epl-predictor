import { AlertCircle } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';

import {
  ApiError,
  fetchBenchmarks,
  fetchHealth,
  fetchTeams,
  fetchUpcomingFixtures,
  postPredict,
} from './api/client';
import { BenchmarksView } from './components/BenchmarksView';
import { EvAnalysisPanel } from './components/EvAnalysisPanel';
import { MatchSelectorForm } from './components/MatchSelectorForm';
import { Navbar } from './components/Navbar';
import type { ActiveTab } from './components/Navbar';
import { ProbabilityPanel } from './components/ProbabilityPanel';
import { ScorelineHeatmap } from './components/ScorelineHeatmap';
import { TeamComparisonCards } from './components/TeamComparisonCards';
import { useTheme } from './hooks/useTheme';
import type {
  BenchmarksResponse,
  HealthResponse,
  PredictRequest,
  PredictResponse,
  TeamsResponse,
  UpcomingFixturesResponse,
} from './types/api';

export default function App() {
  const { theme, isDark, toggleTheme } = useTheme();
  const [activeTab, setActiveTab] = useState<ActiveTab>('predict');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [teams, setTeams] = useState<TeamsResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [upcomingFixtures, setUpcomingFixtures] =
    useState<UpcomingFixturesResponse | null>(null);

  const [homeTeam, setHomeTeam] = useState('');
  const [awayTeam, setAwayTeam] = useState('');
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);

  const [bootLoading, setBootLoading] = useState(true);
  const [predictLoading, setPredictLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const predictAbortRef = useRef<AbortController | null>(null);

  const runPrediction = useCallback(async (req: PredictRequest) => {
    predictAbortRef.current?.abort();
    const controller = new AbortController();
    predictAbortRef.current = controller;

    setPredictLoading(true);
    setErrorMessage(null);

    try {
      const res = await postPredict(req, controller.signal);
      setPrediction(res);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      if (err instanceof ApiError) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage('Could not reach the prediction service. Please try again.');
      }
    } finally {
      if (!controller.signal.aborted) {
        setPredictLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();

    async function bootstrap() {
      setBootLoading(true);
      setErrorMessage(null);
      try {
        const [healthRes, teamsRes, benchRes, upcomingRes] = await Promise.all([
          fetchHealth(controller.signal),
          fetchTeams(controller.signal),
          fetchBenchmarks(controller.signal),
          fetchUpcomingFixtures(controller.signal).catch(() => null),
        ]);
        setHealth(healthRes);
        setTeams(teamsRes);
        setBenchmarks(benchRes);
        setUpcomingFixtures(upcomingRes);

        const activeNames = teamsRes.active_teams.map((t) => t.name);
        const defaultHome = activeNames.includes('Arsenal')
          ? 'Arsenal'
          : (activeNames[0] ?? '');
        const defaultAway = activeNames.includes('Man United')
          ? 'Man United'
          : (activeNames.find((t) => t !== defaultHome) ?? '');

        setHomeTeam(defaultHome);
        setAwayTeam(defaultAway);

        if (defaultHome && defaultAway) {
          await runPrediction({
            home_team: defaultHome,
            away_team: defaultAway,
          });
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          return;
        }
        setErrorMessage(
          err instanceof ApiError
            ? err.message
            : 'Unable to load model data from the API server.',
        );
      } finally {
        if (!controller.signal.aborted) {
          setBootLoading(false);
        }
      }
    }

    void bootstrap();
    return () => {
      controller.abort();
      predictAbortRef.current?.abort();
    };
  }, [runPrediction]);

  return (
    <div className="min-h-screen bg-canvas text-ink transition-colors duration-200 dark:bg-slate-950 dark:text-slate-100">
      <Navbar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {errorMessage && (
          <div
            role="alert"
            className="mb-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm font-medium text-rose-800 dark:border-rose-800/70 dark:bg-rose-950/60 dark:text-rose-200"
          >
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{errorMessage}</span>
          </div>
        )}

        {bootLoading ? (
          <div className="space-y-4" aria-busy="true" aria-label="Loading dashboard">
            <div className="h-36 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900" />
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="h-32 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900" />
              <div className="h-32 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900" />
            </div>
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div className="h-80 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900" />
              <div className="h-80 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900" />
            </div>
          </div>
        ) : activeTab === 'predict' ? (
          <div className="space-y-5">
            {teams && (
              <MatchSelectorForm
                activeTeams={teams.active_teams}
                historicalTeams={teams.historical_teams}
                upcomingFixtures={upcomingFixtures}
                homeTeam={homeTeam}
                awayTeam={awayTeam}
                loading={predictLoading}
                onChangeHome={setHomeTeam}
                onChangeAway={setAwayTeam}
                onSubmit={runPrediction}
              />
            )}

            {prediction && (
              <>
                <TeamComparisonCards data={prediction} />

                <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                  <ProbabilityPanel data={prediction} isDark={isDark} />
                  <ScorelineHeatmap data={prediction} />
                </div>

                {prediction.market_ev && (
                  <EvAnalysisPanel
                    bundle={prediction.market_ev}
                    homeTeam={prediction.matchup.home_team}
                    awayTeam={prediction.matchup.away_team}
                  />
                )}
              </>
            )}
          </div>
        ) : (
          benchmarks && <BenchmarksView data={benchmarks} isDark={isDark} />
        )}
      </main>

      <footer className="mt-8 border-t border-slate-200 bg-white py-4 transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 text-xs text-slate-600 dark:text-slate-400 sm:px-6">
          <span>EPL Match Predictor · Probabilistic Football Analytics Showcase</span>
          <span>
            Read-only statistical forecast · For analytical &amp; educational use only
          </span>
        </div>
      </footer>
    </div>
  );
}
