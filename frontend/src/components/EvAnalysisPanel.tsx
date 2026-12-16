import { AlertTriangle, MinusCircle, TrendingUp } from 'lucide-react';

import type { EvAnalysis } from '../types/api';

interface EvAnalysisPanelProps {
  ev: EvAnalysis;
  homeTeam: string;
  awayTeam: string;
}

export function EvAnalysisPanel({ ev, homeTeam, awayTeam }: EvAnalysisPanelProps) {
  const outcomeName = (code: 'H' | 'D' | 'A') => {
    if (code === 'H') return `${homeTeam} Win (H)`;
    if (code === 'A') return `${awayTeam} Win (A)`;
    return 'Draw (D)';
  };

  return (
    <section
      aria-label="Expected Value analysis against market odds"
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading">
            Expected Value (EV) &amp; Kelly Sizing
          </h2>
          <p className="text-xs text-slate-600">
            Bookmaker margin (vig):{' '}
            <span className="font-mono font-semibold text-slate-900 tabular-nums">
              {(ev.overround * 100).toFixed(2)}%
            </span>{' '}
            · Min EV threshold:{' '}
            <span className="font-mono font-semibold text-slate-900 tabular-nums">
              {(ev.ev_threshold * 100).toFixed(1)}%
            </span>{' '}
            · Stake cap:{' '}
            <span className="font-mono font-semibold text-slate-900 tabular-nums">
              {(ev.max_stake_cap * 100).toFixed(0)}%
            </span>
          </p>
        </div>

        {ev.signal === 'VALUE' && ev.recommended_outcome ? (
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-900">
            <TrendingUp className="h-4 w-4 text-emerald-700" aria-hidden="true" />
            VALUE SIGNAL: {ev.recommended_outcome} ({((ev.recommended_ev ?? 0) * 100).toFixed(1)}% EV ·{' '}
            {((ev.recommended_stake ?? 0) * 100).toFixed(2)}% bankroll)
          </div>
        ) : (
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-100 px-3 py-1.5 text-xs font-semibold text-slate-700">
            <MinusCircle className="h-4 w-4 text-slate-600" aria-hidden="true" />
            PASS — No edge clears {(ev.ev_threshold * 100).toFixed(1)}% EV
          </div>
        )}
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[560px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-xs font-semibold uppercase tracking-wide text-slate-600">
              <th className="py-2 pr-3">Outcome</th>
              <th className="px-2 py-2 text-right">Odds</th>
              <th className="px-2 py-2 text-right">Model</th>
              <th className="px-2 py-2 text-right">De-Vig Market</th>
              <th className="px-2 py-2 text-right">Edge</th>
              <th className="px-2 py-2 text-right">EV</th>
              <th className="py-2 pl-2 text-right">Suggested Stake</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 font-mono text-xs tabular-nums">
            {ev.rows.map((row) => {
              const isRec = ev.signal === 'VALUE' && ev.recommended_outcome === row.outcome;
              return (
                <tr
                  key={row.outcome}
                  className={isRec ? 'bg-emerald-50/70 font-semibold' : 'hover:bg-slate-50'}
                >
                  <td className="py-2.5 pr-3 font-sans text-sm font-medium text-slate-900">
                    {outcomeName(row.outcome)}
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-900">
                    {row.decimal_odds.toFixed(2)}
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-900">
                    {(row.model_prob * 100).toFixed(1)}%
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-700">
                    {(row.market_prob * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`px-2 py-2.5 text-right ${
                      row.edge > 0 ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {row.edge >= 0 ? '+' : ''}
                    {(row.edge * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`px-2 py-2.5 text-right font-semibold ${
                      row.ev > 0 ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {row.ev >= 0 ? '+' : ''}
                    {(row.ev * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 pl-2 text-right text-slate-900">
                    {(row.suggested_stake * 100).toFixed(2)}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Stats-Only Model Limitation Reminder */}
      <div className="mt-4 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-950">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
        <p>
          <strong>Important context:</strong> This ensemble uses historical results and box-score
          statistics only. It does <strong>not</strong> see late-breaking injuries, suspensions,
          starting XI rotation, or cup fatigue. Large EV disagreements with sharp bookmakers often
          reflect team news not yet in match stats—always verify lineups before acting on a signal.
        </p>
      </div>
    </section>
  );
}
