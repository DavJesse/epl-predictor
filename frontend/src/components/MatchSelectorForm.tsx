import {
  ArrowLeftRight,
  Calculator,
  Calendar,
  ChevronDown,
  ChevronUp,
  Edit3,
  Info,
  Loader2,
  Play,
  Radio,
  RotateCcw,
  SlidersHorizontal,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import type { FormEvent } from 'react';

import type {
  BookmakerOddsEntry,
  PredictRequest,
  TeamSnapshot,
  UpcomingFixture,
  UpcomingFixturesResponse,
} from '../types/api';

interface MatchSelectorFormProps {
  activeTeams: TeamSnapshot[];
  historicalTeams: TeamSnapshot[];
  upcomingFixtures: UpcomingFixturesResponse | null;
  homeTeam: string;
  awayTeam: string;
  loading: boolean;
  onChangeHome: (team: string) => void;
  onChangeAway: (team: string) => void;
  onSubmit: (req: PredictRequest) => void;
}

type FixtureMode = 'manual' | 'upcoming';
type OddsSource = 'auto' | 'manual';

function isValidDecimalOdd(n: number): boolean {
  return Number.isFinite(n) && n > 1.01 && n <= 1000;
}

function formatKickoffLabel(isoString: string): string {
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) {
    return isoString.slice(0, 16).replace('T', ' ');
  }
  return new Intl.DateTimeFormat(undefined, {
    weekday: 'short',
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).format(parsed);
}

function formatUpdatedTime(isoString: string | null | undefined): string | null {
  if (!isoString) return null;
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return null;
  return new Intl.DateTimeFormat(undefined, {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).format(parsed);
}

function pickPreferredBookmakerKey(
  fixture: UpcomingFixture,
  preferredKey: string,
): string {
  if (preferredKey && fixture.bookmakers.some((b) => b.key === preferredKey)) {
    return preferredKey;
  }
  if (fixture.bookmakers.some((b) => b.key === 'market_average')) {
    return 'market_average';
  }
  return fixture.bookmakers[0]?.key ?? '';
}

export function MatchSelectorForm({
  activeTeams,
  historicalTeams,
  upcomingFixtures,
  homeTeam,
  awayTeam,
  loading,
  onChangeHome,
  onChangeAway,
  onSubmit,
}: MatchSelectorFormProps) {
  const [fixtureMode, setFixtureMode] = useState<FixtureMode>('manual');
  const [selectedFixtureId, setSelectedFixtureId] = useState('');
  const [oddsSource, setOddsSource] = useState<OddsSource>('auto');
  const [selectedBookmakerKey, setSelectedBookmakerKey] = useState('market_average');

  const [includeHistorical, setIncludeHistorical] = useState(false);
  const [showOdds, setShowOdds] = useState(true);
  const [matchDate, setMatchDate] = useState('');

  // 1X2 odds
  const [oddsH, setOddsH] = useState('');
  const [oddsD, setOddsD] = useState('');
  const [oddsA, setOddsA] = useState('');

  // Over/Under 2.5 odds
  const [oddsOver, setOddsOver] = useState('');
  const [oddsUnder, setOddsUnder] = useState('');

  // BTTS odds
  const [oddsBttsYes, setOddsBttsYes] = useState('');
  const [oddsBttsNo, setOddsBttsNo] = useState('');

  // Shared EV & Kelly settings
  const [evThresholdPct, setEvThresholdPct] = useState('3');
  const [kellyFraction, setKellyFraction] = useState('0.25');
  const [validationError, setValidationError] = useState<string | null>(null);

  const fixtures = upcomingFixtures?.fixtures ?? [];
  const hasUpcomingFixtures = Boolean(upcomingFixtures?.available && fixtures.length > 0);

  const selectedFixture = useMemo(
    () => fixtures.find((f) => f.id === selectedFixtureId) ?? null,
    [fixtures, selectedFixtureId],
  );

  const selectedBookmaker: BookmakerOddsEntry | null = useMemo(() => {
    if (!selectedFixture) return null;
    return (
      selectedFixture.bookmakers.find((b) => b.key === selectedBookmakerKey) ??
      selectedFixture.bookmakers[0] ??
      null
    );
  }, [selectedFixture, selectedBookmakerKey]);

  const teamEloMap = useMemo(() => {
    const map = new Map<string, number>();
    for (const t of [...activeTeams, ...historicalTeams]) {
      map.set(t.name, Math.round(t.elo));
    }
    return map;
  }, [activeTeams, historicalTeams]);

  const selectableTeams = useMemo(() => {
    const list = includeHistorical ? [...activeTeams, ...historicalTeams] : activeTeams;
    return [...list].sort((a, b) => a.name.localeCompare(b.name));
  }, [activeTeams, historicalTeams, includeHistorical]);

  const anyOddsEntered = Boolean(
    oddsH.trim() ||
      oddsD.trim() ||
      oddsA.trim() ||
      oddsOver.trim() ||
      oddsUnder.trim() ||
      oddsBttsYes.trim() ||
      oddsBttsNo.trim(),
  );

  const applyBookmakerOdds = (entry: BookmakerOddsEntry | null) => {
    if (entry?.odds_1x2) {
      setOddsH(entry.odds_1x2.H.toFixed(2));
      setOddsD(entry.odds_1x2.D.toFixed(2));
      setOddsA(entry.odds_1x2.A.toFixed(2));
    } else {
      setOddsH('');
      setOddsD('');
      setOddsA('');
    }

    if (entry?.over_under_2_5_odds) {
      setOddsOver(entry.over_under_2_5_odds.over.toFixed(2));
      setOddsUnder(entry.over_under_2_5_odds.under.toFixed(2));
    } else {
      setOddsOver('');
      setOddsUnder('');
    }
  };

  const handleSelectFixtureMode = (nextMode: FixtureMode) => {
    if (nextMode === fixtureMode) return;
    setFixtureMode(nextMode);
    setValidationError(null);

    if (nextMode === 'upcoming') {
      if (fixtures.length === 0) return;
      const target =
        fixtures.find((f) => f.id === selectedFixtureId) ?? fixtures[0];
      const changedFixture = target.id !== selectedFixtureId;
      setSelectedFixtureId(target.id);
      onChangeHome(target.home_team);
      onChangeAway(target.away_team);
      setMatchDate(target.match_date);
      if (changedFixture) {
        setOddsBttsYes('');
        setOddsBttsNo('');
      }

      const bkKey = pickPreferredBookmakerKey(target, selectedBookmakerKey);
      setSelectedBookmakerKey(bkKey);
      setOddsSource('auto');
      setShowOdds(true);
      const entry = target.bookmakers.find((b) => b.key === bkKey) ?? null;
      applyBookmakerOdds(entry);
    } else {
      setOddsSource('manual');
    }
  };

  const handleFixtureChange = (fixtureId: string) => {
    const target = fixtures.find((f) => f.id === fixtureId);
    if (!target) return;

    setSelectedFixtureId(target.id);
    onChangeHome(target.home_team);
    onChangeAway(target.away_team);
    setMatchDate(target.match_date);
    setOddsBttsYes('');
    setOddsBttsNo('');
    setValidationError(null);

    const bkKey = pickPreferredBookmakerKey(target, selectedBookmakerKey);
    setSelectedBookmakerKey(bkKey);

    if (oddsSource === 'auto') {
      const entry = target.bookmakers.find((b) => b.key === bkKey) ?? null;
      applyBookmakerOdds(entry);
    } else {
      setOddsH('');
      setOddsD('');
      setOddsA('');
      setOddsOver('');
      setOddsUnder('');
    }
  };

  const handleOddsSourceChange = (nextSource: OddsSource) => {
    setOddsSource(nextSource);
    setValidationError(null);
    if (nextSource === 'auto' && selectedFixture) {
      const bkKey = pickPreferredBookmakerKey(selectedFixture, selectedBookmakerKey);
      setSelectedBookmakerKey(bkKey);
      const entry = selectedFixture.bookmakers.find((b) => b.key === bkKey) ?? null;
      applyBookmakerOdds(entry);
    }
  };

  const handleBookmakerChange = (bkKey: string) => {
    setSelectedBookmakerKey(bkKey);
    setOddsSource('auto');
    setValidationError(null);
    if (!selectedFixture) return;
    const entry = selectedFixture.bookmakers.find((b) => b.key === bkKey) ?? null;
    applyBookmakerOdds(entry);
  };

  const handleManualOddEdit = (setter: (value: string) => void, value: string) => {
    setter(value);
    if (fixtureMode === 'upcoming' && oddsSource === 'auto') {
      setOddsSource('manual');
    }
  };

  const handleSwap = () => {
    const prevHome = homeTeam;
    onChangeHome(awayTeam);
    onChangeAway(prevHome);
  };

  const handleClearOdds = () => {
    setOddsH('');
    setOddsD('');
    setOddsA('');
    setOddsOver('');
    setOddsUnder('');
    setOddsBttsYes('');
    setOddsBttsNo('');
    if (fixtureMode === 'upcoming' && oddsSource === 'auto') {
      setOddsSource('manual');
    }
    setValidationError(null);
  };

  const handleSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setValidationError(null);

    if (fixtureMode === 'upcoming' && !selectedFixture) {
      setValidationError('Select an upcoming fixture or switch to Manual Fixture mode.');
      return;
    }

    if (!homeTeam || !awayTeam) {
      setValidationError('Select both a Home club and an Away club.');
      return;
    }
    if (homeTeam === awayTeam) {
      setValidationError('Home and Away clubs must be different.');
      return;
    }

    // Validate 1X2 (all 3 or none)
    const any1x2 = Boolean(oddsH.trim() || oddsD.trim() || oddsA.trim());
    let parsed1x2: { H: number; D: number; A: number } | null = null;
    if (any1x2) {
      const h = Number(oddsH);
      const d = Number(oddsD);
      const a = Number(oddsA);
      if (
        !oddsH.trim() ||
        !oddsD.trim() ||
        !oddsA.trim() ||
        !isValidDecimalOdd(h) ||
        !isValidDecimalOdd(d) ||
        !isValidDecimalOdd(a)
      ) {
        setValidationError(
          'Match Result (1X2): enter valid decimal odds (1.02 – 1000) for all three outcomes (H, D, A).',
        );
        return;
      }
      parsed1x2 = { H: h, D: d, A: a };
    }

    // Validate Over/Under 2.5 (both or none)
    const anyOu = Boolean(oddsOver.trim() || oddsUnder.trim());
    let parsedOu: { over: number; under: number } | null = null;
    if (anyOu) {
      const o = Number(oddsOver);
      const u = Number(oddsUnder);
      if (!oddsOver.trim() || !oddsUnder.trim() || !isValidDecimalOdd(o) || !isValidDecimalOdd(u)) {
        setValidationError(
          'Over/Under 2.5 Goals: enter valid decimal odds (1.02 – 1000) for both Over 2.5 and Under 2.5.',
        );
        return;
      }
      parsedOu = { over: o, under: u };
    }

    // Validate BTTS (both or none)
    const anyBtts = Boolean(oddsBttsYes.trim() || oddsBttsNo.trim());
    let parsedBtts: { yes: number; no: number } | null = null;
    if (anyBtts) {
      const y = Number(oddsBttsYes);
      const n = Number(oddsBttsNo);
      if (
        !oddsBttsYes.trim() ||
        !oddsBttsNo.trim() ||
        !isValidDecimalOdd(y) ||
        !isValidDecimalOdd(n)
      ) {
        setValidationError(
          'Both Teams To Score (BTTS): enter valid decimal odds (1.02 – 1000) for both Yes and No.',
        );
        return;
      }
      parsedBtts = { yes: y, no: n };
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
      odds: parsed1x2,
      over_under_2_5_odds: parsedOu,
      btts_odds: parsedBtts,
      ev_threshold: evPct / 100,
      kelly_fraction: Number.isFinite(kelly) && kelly > 0 && kelly <= 0.5 ? kelly : 0.25,
    });
  };

  const inputClasses =
    'w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-sm tabular-nums text-slate-900 placeholder:text-slate-400 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-blue-400 dark:focus:ring-blue-400/25';

  const freshnessLabel = formatUpdatedTime(
    selectedBookmaker?.last_update ?? upcomingFixtures?.cached_at_utc,
  );
  const isAutoFilled = fixtureMode === 'upcoming' && oddsSource === 'auto' && Boolean(selectedBookmaker);

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900 sm:p-5"
      noValidate
    >
      {/* Header & Fixture Mode Toggle */}
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading dark:text-blue-300">
            Fixture Configuration
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Pick a Premier League matchup manually or select a scheduled upcoming gameweek fixture with live bookmaker odds.
          </p>
        </div>

        {/* Segmented Mode Control (anchored consistently top-right in both modes) */}
        <div
          role="group"
          aria-label="Fixture selection mode"
          className="inline-flex shrink-0 rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800"
        >
          <button
            type="button"
            onClick={() => handleSelectFixtureMode('manual')}
            aria-pressed={fixtureMode === 'manual'}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
              fixtureMode === 'manual'
                ? 'bg-white text-primary shadow-sm dark:bg-slate-900 dark:text-blue-300'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
            Manual Fixture
          </button>
          <button
            type="button"
            onClick={() => handleSelectFixtureMode('upcoming')}
            aria-pressed={fixtureMode === 'upcoming'}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
              fixtureMode === 'upcoming'
                ? 'bg-white text-primary shadow-sm dark:bg-slate-900 dark:text-blue-300'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            <Calendar className="h-3.5 w-3.5" aria-hidden="true" />
            Upcoming Gameweek
            {hasUpcomingFixtures && (
              <span className="rounded-full bg-blue-100 px-1.5 py-0.5 font-mono text-[10px] font-bold leading-none text-primary dark:bg-blue-950 dark:text-blue-300">
                {fixtures.length}
              </span>
            )}
          </button>
        </div>
      </div>

      {/* Mode A: Manual Home vs Away Selector Grid */}
      {fixtureMode === 'manual' ? (
        <div className="space-y-2.5">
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
      ) : hasUpcomingFixtures ? (
        /* Mode B: Upcoming Gameweek Fixture Picker */
        <div className="space-y-2.5">
          <div className="grid grid-cols-1 items-end gap-3 md:grid-cols-[1fr_auto]">
            <div>
              <label
                htmlFor="upcoming-fixture-select"
                className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300"
              >
                Upcoming Premier League Fixture
              </label>
              <select
                id="upcoming-fixture-select"
                value={selectedFixtureId}
                onChange={(e) => handleFixtureChange(e.target.value)}
                className="w-full cursor-pointer rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors duration-150 hover:border-slate-400 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:border-slate-600 dark:focus:border-blue-400 dark:focus:ring-blue-400/25"
              >
                {fixtures.map((fix) => {
                  const firmCount = fix.bookmakers.filter(
                    (b) => b.key !== 'market_average',
                  ).length;
                  return (
                    <option key={fix.id} value={fix.id}>
                      {formatKickoffLabel(fix.commence_time)} — {fix.home_team} vs {fix.away_team}
                      {firmCount > 0 ? ` (${firmCount} bookmakers)` : ''}
                    </option>
                  );
                })}
              </select>
            </div>

            <button
              type="submit"
              disabled={loading || !selectedFixture}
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

          {selectedFixture && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
              <span>
                <strong className="font-semibold text-slate-800 dark:text-slate-200">
                  {selectedFixture.home_team}
                </strong>
                {teamEloMap.has(selectedFixture.home_team) && (
                  <span className="ml-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    (Elo {teamEloMap.get(selectedFixture.home_team)})
                  </span>
                )}
                <span className="mx-1.5 text-slate-400">vs</span>
                <strong className="font-semibold text-slate-800 dark:text-slate-200">
                  {selectedFixture.away_team}
                </strong>
                {teamEloMap.has(selectedFixture.away_team) && (
                  <span className="ml-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    (Elo {teamEloMap.get(selectedFixture.away_team)})
                  </span>
                )}
              </span>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Match Date: {selectedFixture.match_date}
              </span>
            </div>
          )}
        </div>
      ) : (
        /* Graceful fallback when ODDS_API_KEY is unset or upstream feed unavailable */
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50/80 px-4 py-3 text-xs text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-200"
        >
          <div className="flex items-start gap-2">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden="true" />
            <p>
              {upcomingFixtures?.message ??
                'Live upcoming fixtures are currently unavailable. Switch to Manual Fixture mode to pick clubs and enter bookmaker odds directly.'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => handleSelectFixtureMode('manual')}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-amber-300 bg-white px-3 py-1.5 text-xs font-semibold text-amber-900 transition-colors hover:bg-amber-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-500 dark:border-amber-700 dark:bg-slate-900 dark:text-amber-200 dark:hover:bg-amber-950"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
            Switch to Manual Fixture
          </button>
        </div>
      )}

      {/* Collapsible Multi-Market Odds & Match Context Drawer */}
      <div className="mt-4 border-t border-slate-100 pt-3 dark:border-slate-800">
        <div className="flex flex-wrap items-center justify-between gap-2">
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

          {showOdds && anyOddsEntered && (
            <button
              type="button"
              onClick={handleClearOdds}
              className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-slate-300 bg-slate-50 px-2 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 dark:hover:text-white"
            >
              <RotateCcw className="h-3 w-3" aria-hidden="true" />
              Clear All Odds
            </button>
          )}
        </div>

        {showOdds && (
          <div className="mt-3 space-y-3">
            {/* Upcoming Fixture Odds Source & Bookmaker Picker Bar */}
            {fixtureMode === 'upcoming' && selectedFixture && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-blue-200/80 bg-blue-50/60 px-3 py-2.5 dark:border-blue-900/70 dark:bg-blue-950/30">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300">
                    Odds Source
                  </span>
                  <div
                    role="group"
                    aria-label="Odds input source"
                    className="inline-flex rounded-md border border-slate-200 bg-white p-0.5 dark:border-slate-700 dark:bg-slate-900"
                  >
                    <button
                      type="button"
                      onClick={() => handleOddsSourceChange('auto')}
                      aria-pressed={oddsSource === 'auto'}
                      className={`inline-flex cursor-pointer items-center gap-1 rounded px-2.5 py-1 text-xs font-semibold transition-colors duration-150 ${
                        oddsSource === 'auto'
                          ? 'bg-primary text-white dark:bg-blue-600'
                          : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                      }`}
                    >
                      <Radio className="h-3 w-3" aria-hidden="true" />
                      Auto-Fetch Odds
                    </button>
                    <button
                      type="button"
                      onClick={() => handleOddsSourceChange('manual')}
                      aria-pressed={oddsSource === 'manual'}
                      className={`inline-flex cursor-pointer items-center gap-1 rounded px-2.5 py-1 text-xs font-semibold transition-colors duration-150 ${
                        oddsSource === 'manual'
                          ? 'bg-primary text-white dark:bg-blue-600'
                          : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                      }`}
                    >
                      <Edit3 className="h-3 w-3" aria-hidden="true" />
                      Manual Entry
                    </button>
                  </div>
                </div>

                {oddsSource === 'auto' ? (
                  <div className="flex flex-wrap items-center gap-2.5">
                    <label
                      htmlFor="bookmaker-select"
                      className="text-xs font-semibold text-slate-700 dark:text-slate-300"
                    >
                      Bookmaker
                    </label>
                    <select
                      id="bookmaker-select"
                      value={selectedBookmaker?.key ?? ''}
                      onChange={(e) => handleBookmakerChange(e.target.value)}
                      disabled={selectedFixture.bookmakers.length === 0}
                      className="cursor-pointer rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-semibold text-slate-900 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 disabled:cursor-not-allowed disabled:opacity-60 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:border-blue-400"
                    >
                      {selectedFixture.bookmakers.length === 0 ? (
                        <option value="">No bookmaker odds posted yet</option>
                      ) : (
                        selectedFixture.bookmakers.map((bk) => (
                          <option key={bk.key} value={bk.key}>
                            {bk.title}
                            {bk.over_under_2_5_odds ? ' (1X2 + O/U 2.5)' : ' (1X2 only)'}
                          </option>
                        ))
                      )}
                    </select>
                    {freshnessLabel && (
                      <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        Updated {freshnessLabel}
                      </span>
                    )}
                  </div>
                ) : (
                  <p className="text-xs text-slate-600 dark:text-slate-400">
                    Enter exact odds from your preferred bookmaker (e.g., SportPesa).
                  </p>
                )}
              </div>
            )}

            {/* Market Groups Grid */}
            <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
              {/* Group 1: 1X2 */}
              <fieldset className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40">
                <legend className="px-1 font-mono text-[11px] font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300">
                  Match Result (1X2)
                </legend>
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label
                      htmlFor="odds-home"
                      className="mb-1 block text-[11px] font-medium text-slate-700 dark:text-slate-300"
                    >
                      Home (H)
                    </label>
                    <input
                      id="odds-home"
                      type="number"
                      step="0.01"
                      min="1.02"
                      max="1000"
                      placeholder="1.75"
                      value={oddsH}
                      onChange={(e) => handleManualOddEdit(setOddsH, e.target.value)}
                      className={inputClasses}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="odds-draw"
                      className="mb-1 block text-[11px] font-medium text-slate-700 dark:text-slate-300"
                    >
                      Draw (D)
                    </label>
                    <input
                      id="odds-draw"
                      type="number"
                      step="0.01"
                      min="1.02"
                      max="1000"
                      placeholder="3.80"
                      value={oddsD}
                      onChange={(e) => handleManualOddEdit(setOddsD, e.target.value)}
                      className={inputClasses}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="odds-away"
                      className="mb-1 block text-[11px] font-medium text-slate-700 dark:text-slate-300"
                    >
                      Away (A)
                    </label>
                    <input
                      id="odds-away"
                      type="number"
                      step="0.01"
                      min="1.02"
                      max="1000"
                      placeholder="4.80"
                      value={oddsA}
                      onChange={(e) => handleManualOddEdit(setOddsA, e.target.value)}
                      className={inputClasses}
                    />
                  </div>
                </div>
                {isAutoFilled && selectedBookmaker?.odds_1x2 && (
                  <p className="mt-1.5 text-[11px] text-blue-700 dark:text-blue-300">
                    Auto-filled from {selectedBookmaker.title} · edit any field to customize
                  </p>
                )}
              </fieldset>

              {/* Group 2: Over / Under 2.5 */}
              <fieldset className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40">
                <legend className="px-1 font-mono text-[11px] font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300">
                  Over / Under 2.5 Goals
                </legend>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label
                      htmlFor="odds-over"
                      className="mb-1 block text-[11px] font-medium text-slate-700 dark:text-slate-300"
                    >
                      Over 2.5
                    </label>
                    <input
                      id="odds-over"
                      type="number"
                      step="0.01"
                      min="1.02"
                      max="1000"
                      placeholder="1.72"
                      value={oddsOver}
                      onChange={(e) => handleManualOddEdit(setOddsOver, e.target.value)}
                      className={inputClasses}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="odds-under"
                      className="mb-1 block text-[11px] font-medium text-slate-700 dark:text-slate-300"
                    >
                      Under 2.5
                    </label>
                    <input
                      id="odds-under"
                      type="number"
                      step="0.01"
                      min="1.02"
                      max="1000"
                      placeholder="2.15"
                      value={oddsUnder}
                      onChange={(e) => handleManualOddEdit(setOddsUnder, e.target.value)}
                      className={inputClasses}
                    />
                  </div>
                </div>
                {isAutoFilled &&
                  (selectedBookmaker?.over_under_2_5_odds ? (
                    <p className="mt-1.5 text-[11px] text-blue-700 dark:text-blue-300">
                      Auto-filled from {selectedBookmaker.title}
                    </p>
                  ) : (
                    <p className="mt-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                      2.5 goals line not posted by {selectedBookmaker?.title} · enter manually
                    </p>
                  ))}
              </fieldset>

              {/* Group 3: BTTS */}
              <fieldset className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40">
                <legend className="px-1 font-mono text-[11px] font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300">
                  Both Teams To Score (BTTS)
                </legend>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label
                      htmlFor="odds-btts-yes"
                      className="mb-1 block text-[11px] font-medium text-slate-700 dark:text-slate-300"
                    >
                      BTTS Yes
                    </label>
                    <input
                      id="odds-btts-yes"
                      type="number"
                      step="0.01"
                      min="1.02"
                      max="1000"
                      placeholder="2.05"
                      value={oddsBttsYes}
                      onChange={(e) => setOddsBttsYes(e.target.value)}
                      className={inputClasses}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="odds-btts-no"
                      className="mb-1 block text-[11px] font-medium text-slate-700 dark:text-slate-300"
                    >
                      BTTS No
                    </label>
                    <input
                      id="odds-btts-no"
                      type="number"
                      step="0.01"
                      min="1.02"
                      max="1000"
                      placeholder="1.78"
                      value={oddsBttsNo}
                      onChange={(e) => setOddsBttsNo(e.target.value)}
                      className={inputClasses}
                    />
                  </div>
                </div>
                {fixtureMode === 'upcoming' && (
                  <p className="mt-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                    Manual entry · not included in bulk live odds feed
                  </p>
                )}
              </fieldset>
            </div>

            {/* Shared EV, Kelly & Date Row */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label
                  htmlFor="ev-threshold"
                  className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Min EV Threshold (%)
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
                  Fixture Date {fixtureMode === 'upcoming' ? '(Scheduled)' : '(Optional)'}
                </label>
                <input
                  id="match-date"
                  type="date"
                  value={matchDate}
                  onChange={(e) => setMatchDate(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:border-blue-400 dark:focus:ring-blue-400/25"
                />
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
