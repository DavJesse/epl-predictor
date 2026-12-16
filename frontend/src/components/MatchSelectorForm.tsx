import { ArrowLeftRight, Calculator, ChevronDown, ChevronUp, Loader2, Play, RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { FormEvent } from 'react';

import type { PredictRequest, TeamSnapshot } from '../types/api';

interface MatchSelectorFormProps {
  activeTeams: TeamSnapshot[];
  historicalTeams: TeamSnapshot[];
  homeTeam: string;
  awayTeam: string;
  loading: boolean;
  onChangeHome: (team: string) => void;
  onChangeAway: (team: string) => void;
  onSubmit: (req: PredictRequest) => void;
}

export function MatchSelectorForm({
  activeTeams,
  historicalTeams,
  homeTeam,
  awayTeam,
  loading,
  onChangeHome,
  onChangeAway,
  onSubmit,
}: MatchSelectorFormProps) {
  const [includeHistorical, setIncludeHistorical] = useState(false);
  const [showOdds, setShowOdds] = useState(true);
  const [matchDate, setMatchDate] = useState('');
  const [oddsH, setOddsH] = useState('');
  const [oddsD, setOddsD] = useState('');
  const [oddsA, setOddsA] = useState('');
  const [evThresholdPct, setEvThresholdPct] = useState('3');
  const [kellyFraction, setKellyFraction] = useState('0.25');
  const [validationError, setValidationError] = useState<string | null>(null);

  const selectableTeams = useMemo(() => {
    const list = includeHistorical ? [...activeTeams, ...historicalTeams] : activeTeams;
    return [...list].sort((a, b) => a.name.localeCompare(b.name));
  }, [activeTeams, historicalTeams, includeHistorical]);

  const handleSwap = () => {
    const prevHome = homeTeam;
    onChangeHome(awayTeam);
    onChangeAway(prevHome);
  };

  const handleClearOdds = () => {
    setOddsH('');
    setOddsD('');
    setOddsA('');
    setValidationError(null);
  };

  const handleSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setValidationError(null);

    if (!homeTeam || !awayTeam) {
      setValidationError('Select both a Home club and an Away club.');
      return;
    }
    if (homeTeam === awayTeam) {
      setValidationError('Home and Away clubs must be different.');
      return;
    }

    const anyOddsEntered = Boolean(oddsH.trim() || oddsD.trim() || oddsA.trim());
    let parsedOdds: { H: number; D: number; A: number } | null = null;

    if (anyOddsEntered) {
      const h = Number(oddsH);
      const d = Number(oddsD);
      const a = Number(oddsA);
      if (
        !Number.isFinite(h) ||
        !Number.isFinite(d) ||
        !Number.isFinite(a) ||
        h <= 1.01 ||
        d <= 1.01 ||
        a <= 1.01 ||
        h > 1000 ||
        d > 1000 ||
        a > 1000
      ) {
        setValidationError('Enter valid decimal odds between 1.02 and 1000 for all three outcomes (H, D, A).');
        return;
      }
      parsedOdds = { H: h, D: d, A: a };
    }

    const evPct = Number(evThresholdPct);
    const kelly = Number(kellyFraction);
    if (!Number.isFinite(evPct) || evPct < 0 || evPct > 50) {
      setValidationError('Minimum EV threshold must be between 0% and 50%.');
      return;
    }

    onSubmit({
      home_team: homeTeam,
      away_team: awayTeam,
      match_date: matchDate || null,
      odds: parsedOdds,
      ev_threshold: evPct / 100,
      kelly_fraction: Number.isFinite(kelly) && kelly > 0 && kelly <= 0.5 ? kelly : 0.25,
    });
  };

  const inputClasses =
    'w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-sm tabular-nums text-slate-900 placeholder:text-slate-400 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-blue-400 dark:focus:ring-blue-400/25';

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900 sm:p-5"
      noValidate
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading dark:text-blue-300">
            Fixture Configuration
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Pick a Premier League matchup and optionally supply bookmaker decimal odds for EV sizing.
          </p>
        </div>

        <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300">
          <input
            type="checkbox"
            checked={includeHistorical}
            onChange={(e) => setIncludeHistorical(e.target.checked)}
            className="h-4 w-4 cursor-pointer rounded border-slate-300 text-primary focus:ring-primary dark:border-slate-600 dark:bg-slate-800"
          />
          Include relegated / historical clubs
        </label>
      </div>

      {/* Home vs Away Selector Grid */}
      <div className="grid grid-cols-1 items-end gap-3 md:grid-cols-[1fr_auto_1fr_auto]">
        <div>
          <label
            htmlFor="home-team-select"
            className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300"
          >
            Home Club
          </label>
          <select
            id="home-team-select"
            value={homeTeam}
            onChange={(e) => onChangeHome(e.target.value)}
            className="w-full cursor-pointer rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors duration-150 hover:border-slate-400 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:border-slate-600 dark:focus:border-blue-400 dark:focus:ring-blue-400/25"
          >
            {selectableTeams.map((t) => (
              <option key={t.name} value={t.name} disabled={t.name === awayTeam}>
                {t.name} (Elo {Math.round(t.elo)})
              </option>
            ))}
          </select>
        </div>

        <div className="flex justify-center">
          <button
            type="button"
            onClick={handleSwap}
            title="Swap Home and Away clubs"
            aria-label="Swap Home and Away clubs"
            className="inline-flex h-10 w-10 cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-slate-50 text-slate-700 transition-colors duration-150 hover:border-primary hover:bg-blue-50 hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-blue-400 dark:hover:bg-slate-700 dark:hover:text-blue-300"
          >
            <ArrowLeftRight className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div>
          <label
            htmlFor="away-team-select"
            className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300"
          >
            Away Club
          </label>
          <select
            id="away-team-select"
            value={awayTeam}
            onChange={(e) => onChangeAway(e.target.value)}
            className="w-full cursor-pointer rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors duration-150 hover:border-slate-400 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:border-slate-600 dark:focus:border-blue-400 dark:focus:ring-blue-400/25"
          >
            {selectableTeams.map((t) => (
              <option key={t.name} value={t.name} disabled={t.name === homeTeam}>
                {t.name} (Elo {Math.round(t.elo)})
              </option>
            ))}
          </select>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="inline-flex h-10 cursor-pointer items-center justify-center gap-2 rounded-lg bg-primary px-5 text-sm font-semibold text-white shadow-sm transition-colors duration-150 hover:bg-blue-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60 dark:bg-blue-600 dark:hover:bg-blue-500 dark:focus-visible:ring-blue-400 dark:focus-visible:ring-offset-slate-900"
        >
          {loading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              Predicting…
            </>
          ) : (
            <>
              <Play className="h-4 w-4" aria-hidden="true" />
              Run Forecast
            </>
          )}
        </button>
      </div>

      {/* Collapsible Odds & Match Context Drawer */}
      <div className="mt-4 border-t border-slate-100 pt-3 dark:border-slate-800">
        <button
          type="button"
          onClick={() => setShowOdds((prev) => !prev)}
          className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-primary hover:text-blue-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:text-blue-400 dark:hover:text-blue-300"
        >
          <Calculator className="h-3.5 w-3.5" aria-hidden="true" />
          Bookmaker Decimal Odds &amp; EV Options (Optional)
          {showOdds ? (
            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          )}
        </button>

        {showOdds && (
          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
            <div>
              <label
                htmlFor="odds-home"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Home Odds (H)
              </label>
              <input
                id="odds-home"
                type="number"
                step="0.01"
                min="1.02"
                max="1000"
                placeholder="e.g. 1.75"
                value={oddsH}
                onChange={(e) => setOddsH(e.target.value)}
                className={inputClasses}
              />
            </div>

            <div>
              <label
                htmlFor="odds-draw"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Draw Odds (D)
              </label>
              <input
                id="odds-draw"
                type="number"
                step="0.01"
                min="1.02"
                max="1000"
                placeholder="e.g. 3.80"
                value={oddsD}
                onChange={(e) => setOddsD(e.target.value)}
                className={inputClasses}
              />
            </div>

            <div>
              <label
                htmlFor="odds-away"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Away Odds (A)
              </label>
              <input
                id="odds-away"
                type="number"
                step="0.01"
                min="1.02"
                max="1000"
                placeholder="e.g. 4.80"
                value={oddsA}
                onChange={(e) => setOddsA(e.target.value)}
                className={inputClasses}
              />
            </div>

            <div>
              <label
                htmlFor="ev-threshold"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Min EV (%)
              </label>
              <input
                id="ev-threshold"
                type="number"
                step="0.5"
                min="0"
                max="50"
                value={evThresholdPct}
                onChange={(e) => setEvThresholdPct(e.target.value)}
                className={inputClasses}
              />
            </div>

            <div>
              <label
                htmlFor="kelly-fraction"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Kelly Sizing
              </label>
              <select
                id="kelly-fraction"
                value={kellyFraction}
                onChange={(e) => setKellyFraction(e.target.value)}
                className="w-full cursor-pointer rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:border-blue-400 dark:focus:ring-blue-400/25"
              >
                <option value="0.25">1/4 Kelly (Default)</option>
                <option value="0.125">1/8 Kelly (Ultra-Safe)</option>
                <option value="0.5">1/2 Kelly (Aggressive)</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="match-date"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Fixture Date
              </label>
              <div className="flex items-center gap-1.5">
                <input
                  id="match-date"
                  type="date"
                  value={matchDate}
                  onChange={(e) => setMatchDate(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-900 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:border-blue-400 dark:focus:ring-blue-400/25"
                />
                {(oddsH || oddsD || oddsA) && (
                  <button
                    type="button"
                    onClick={handleClearOdds}
                    title="Clear odds"
                    aria-label="Clear bookmaker odds"
                    className="inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-slate-50 text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 dark:hover:text-white"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {validationError && (
        <div
          role="alert"
          className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-800 dark:border-rose-800/70 dark:bg-rose-950/60 dark:text-rose-200"
        >
          {validationError}
        </div>
      )}
    </form>
  );
}
