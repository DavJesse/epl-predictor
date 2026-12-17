import { Grid3X3, Target } from 'lucide-react';
import { useState } from 'react';

import type { PredictResponse } from '../types/api';

interface ScorelineHeatmapProps {
  data: PredictResponse;
}

export function ScorelineHeatmap({ data }: ScorelineHeatmapProps) {
  const { home_team, away_team } = data.matchup;
  const {
    expected_home_goals,
    expected_away_goals,
    over_2_5,
    btts,
    over_under_2_5,
    btts_market,
    top_scorelines,
    scoreline_matrix,
  } = data.forecast;

  const fairOver = over_under_2_5?.fair_odds?.over ?? 1 / Math.max(over_2_5, 1e-6);
  const fairUnder = over_under_2_5?.fair_odds?.under ?? 1 / Math.max(1 - over_2_5, 1e-6);
  const fairBttsYes = btts_market?.fair_odds?.yes ?? 1 / Math.max(btts, 1e-6);
  const fairBttsNo = btts_market?.fair_odds?.no ?? 1 / Math.max(1 - btts, 1e-6);

  const [hovered, setHovered] = useState<{ h: number; a: number; prob: number } | null>(null);

  const flatProbs = scoreline_matrix.flat();
  const maxProb = Math.max(...flatProbs, 0.01);

  const cellStyle = (prob: number) => {
    const ratio = Math.min(prob / maxProb, 1);
    if (ratio >= 0.78) {
      return 'bg-primary text-white font-semibold dark:bg-blue-500 dark:text-white';
    }
    if (ratio >= 0.55) {
      return 'bg-blue-600 text-white font-semibold dark:bg-blue-600 dark:text-white';
    }
    if (ratio >= 0.35) {
      return 'bg-blue-300 text-slate-950 font-medium dark:bg-blue-800 dark:text-blue-100';
    }
    if (ratio >= 0.16) {
      return 'bg-blue-100 text-slate-900 dark:bg-blue-950 dark:text-blue-200';
    }
    return 'bg-slate-50 text-slate-600 dark:bg-slate-800/80 dark:text-slate-400';
  };

  const outcomeLabel = (h: number, a: number) => {
    if (h > a) return `${home_team} Win`;
    if (h < a) return `${away_team} Win`;
    return 'Draw';
  };

  return (
    <section
      aria-label="Expected goals and scoreline probabilities"
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900 sm:p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Target className="h-4 w-4 text-primary dark:text-blue-400" aria-hidden="true" />
          <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading dark:text-blue-300">
            Goals &amp; Scoreline Matrix (Dixon-Coles)
          </h2>
        </div>
        <span className="font-mono text-xs text-slate-600 dark:text-slate-400">0–5 Goals Grid</span>
      </div>

      {/* Goal Market KPIs */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/80">
          <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            Expected Goals
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-heading tabular-nums dark:text-slate-100">
            {expected_home_goals.toFixed(2)}{' '}
            <span className="font-normal text-slate-400 dark:text-slate-500">–</span>{' '}
            {expected_away_goals.toFixed(2)}
          </div>
          <div className="text-[11px] text-slate-600 dark:text-slate-400">
            {home_team} vs {away_team}
          </div>
        </div>

        <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/80">
          <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            Over 2.5 Goals
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-slate-900 tabular-nums dark:text-slate-100">
            {(over_2_5 * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-600 dark:text-slate-400">
            Under 2.5: {((1 - over_2_5) * 100).toFixed(1)}%
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-slate-600 tabular-nums dark:text-slate-400">
            Fair: {fairOver.toFixed(2)} / {fairUnder.toFixed(2)}
          </div>
        </div>

        <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/80">
          <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            Both Teams To Score
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-slate-900 tabular-nums dark:text-slate-100">
            {(btts * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-600 dark:text-slate-400">
            BTTS No: {((1 - btts) * 100).toFixed(1)}%
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-slate-600 tabular-nums dark:text-slate-400">
            Fair: {fairBttsYes.toFixed(2)} / {fairBttsNo.toFixed(2)}
          </div>
        </div>
      </div>

      {/* Top 3 Most Likely Scorelines */}
      <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
        <span className="font-semibold text-slate-700 dark:text-slate-300">Top Scorelines:</span>
        {top_scorelines.map((s) => (
          <span
            key={`${s.home_goals}-${s.away_goals}`}
            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono font-medium text-slate-900 tabular-nums dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
          >
            {s.home_goals}–{s.away_goals}
            <span className="text-slate-600 dark:text-slate-400">({(s.prob * 100).toFixed(1)}%)</span>
          </span>
        ))}
      </div>

      {/* 6x6 Interactive Heatmap */}
      <div className="mt-4 overflow-x-auto">
        <div className="mb-1.5 flex items-center justify-between text-xs text-slate-600 dark:text-slate-400">
          <span className="inline-flex items-center gap-1 font-medium">
            <Grid3X3 className="h-3.5 w-3.5 text-primary dark:text-blue-400" aria-hidden="true" />
            Rows: {home_team} Goals · Columns: {away_team} Goals
          </span>
          <span className="font-mono text-xs text-slate-700 tabular-nums dark:text-slate-300">
            {hovered
              ? `${hovered.h}–${hovered.a} (${outcomeLabel(hovered.h, hovered.a)}): ${(hovered.prob * 100).toFixed(2)}%`
              : 'Hover a cell for exact scoreline'}
          </span>
        </div>

        <table className="w-full min-w-[320px] border-collapse font-mono text-xs tabular-nums">
          <thead>
            <tr>
              <th className="p-1.5 text-left text-[11px] font-semibold text-slate-500 dark:text-slate-400">
                H \ A
              </th>
              {[0, 1, 2, 3, 4, 5].map((a) => (
                <th
                  key={a}
                  className="p-1.5 text-center font-semibold text-slate-700 dark:text-slate-300"
                >
                  {a}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {scoreline_matrix.map((row, h) => (
              <tr key={h}>
                <th className="p-1.5 text-left font-semibold text-slate-700 dark:text-slate-300">
                  {h}
                </th>
                {row.map((prob, a) => {
                  const isDiag = h === a;
                  return (
                    <td key={`${h}-${a}`} className="p-0.5">
                      <button
                        type="button"
                        onMouseEnter={() => setHovered({ h, a, prob })}
                        onFocus={() => setHovered({ h, a, prob })}
                        onMouseLeave={() => setHovered(null)}
                        aria-label={`${home_team} ${h}, ${away_team} ${a}: ${(prob * 100).toFixed(1)} percent`}
                        className={`w-full cursor-pointer rounded py-2 text-center transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${cellStyle(prob)} ${
                          isDiag ? 'ring-1 ring-inset ring-amber-400/80 dark:ring-amber-400/70' : ''
                        }`}
                      >
                        {(prob * 100).toFixed(1)}%
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
