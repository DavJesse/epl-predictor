import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Info,
  MinusCircle,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';

import type { AnyOutcomeKey, MarketEvAnalysis, MarketEvBundle, MarketKey, RiskTier } from '../types/api';

interface EvAnalysisPanelProps {
  bundle: MarketEvBundle;
  homeTeam: string;
  awayTeam: string;
}

const MARKET_META: Record<MarketKey, { shortLabel: string; fullLabel: string }> = {
  match_result_1x2: { shortLabel: '1X2', fullLabel: 'Match Result (1X2)' },
  over_under_2_5: { shortLabel: 'Over/Under 2.5', fullLabel: 'Over / Under 2.5 Goals' },
  btts: { shortLabel: 'BTTS', fullLabel: 'Both Teams To Score (BTTS)' },
};

const MARKET_ORDER: MarketKey[] = ['match_result_1x2', 'over_under_2_5', 'btts'];

function RiskBadge({ tier, lossProb }: { tier: RiskTier; lossProb: number }) {
  const styles: Record<RiskTier, string> = {
    LOW: 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-800/80 dark:bg-emerald-950/60 dark:text-emerald-300',
    MODERATE:
      'border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/50 dark:text-amber-300',
    HIGH: 'border-rose-200 bg-rose-50 text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-300',
  };

  return (
    <span
      title={`Estimated loss probability: ${(lossProb * 100).toFixed(1)}%`}
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ${styles[tier]}`}
    >
      {tier}
    </span>
  );
}

export function EvAnalysisPanel({ bundle, homeTeam, awayTeam }: EvAnalysisPanelProps) {
  const availableMarkets = useMemo<MarketEvAnalysis[]>(() => {
    const list: MarketEvAnalysis[] = [];
    for (const key of MARKET_ORDER) {
      const m = bundle[key];
      if (m) {
        list.push(m);
      }
    }
    return list;
  }, [bundle]);

  const [activeIndex, setActiveIndex] = useState(0);

  // Reset to first available market (preferring a VALUE market if present) whenever bundle updates
  useEffect(() => {
    const firstValueIdx = availableMarkets.findIndex((m) => m.signal === 'VALUE');
    setActiveIndex(firstValueIdx >= 0 ? firstValueIdx : 0);
  }, [availableMarkets]);

  if (availableMarkets.length === 0) {
    return null;
  }

  const safeIndex = Math.min(activeIndex, availableMarkets.length - 1);
  const current = availableMarkets[safeIndex];
  const hasMultiple = availableMarkets.length > 1;
  const isExposureCapped = bundle.combined_raw_stake > bundle.total_match_stake_cap + 1e-6;

  const handlePrev = () => {
    setActiveIndex((prev) => (prev - 1 + availableMarkets.length) % availableMarkets.length);
  };

  const handleNext = () => {
    setActiveIndex((prev) => (prev + 1) % availableMarkets.length);
  };

  const outcomeName = (code: AnyOutcomeKey) => {
    switch (code) {
      case 'H':
        return `${homeTeam} Win (H)`;
      case 'A':
        return `${awayTeam} Win (A)`;
      case 'D':
        return 'Draw (D)';
      case 'over':
        return 'Over 2.5 Goals';
      case 'under':
        return 'Under 2.5 Goals';
      case 'yes':
        return 'BTTS — Yes';
      case 'no':
        return 'BTTS — No';
    }
  };

  const activeMeta = MARKET_META[current.market];

  return (
    <section
      aria-label="Expected Value and risk analysis across markets"
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900 sm:p-5"
    >
      {/* Header + Market Carousel Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading dark:text-blue-300">
            Expected Value (EV) &amp; Risk — {activeMeta.fullLabel}
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Bookmaker margin (vig):{' '}
            <span className="font-mono font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {(current.overround * 100).toFixed(2)}%
            </span>{' '}
            · Min EV:{' '}
            <span className="font-mono font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {(current.ev_threshold * 100).toFixed(1)}%
            </span>{' '}
            · Match cap:{' '}
            <span className="font-mono font-semibold text-slate-900 tabular-nums dark:text-slate-100">
              {(bundle.total_match_stake_cap * 100).toFixed(0)}%
            </span>
          </p>
        </div>

        {/* Left / Right Arrows + Clickable Market Pills */}
        {hasMultiple && (
          <div
            className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1 dark:border-slate-700 dark:bg-slate-800/80"
            role="group"
            aria-label="Switch EV market"
          >
            <button
              type="button"
              onClick={handlePrev}
              aria-label="Previous market"
              title="Previous market"
              className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md text-slate-700 transition-colors hover:bg-slate-200/80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:text-slate-300 dark:hover:bg-slate-700"
            >
              <ChevronLeft className="h-4 w-4" aria-hidden="true" />
            </button>

            {availableMarkets.map((m, idx) => {
              const isSelected = idx === safeIndex;
              const isValue = m.signal === 'VALUE';
              return (
                <button
                  key={m.market}
                  type="button"
                  onClick={() => setActiveIndex(idx)}
                  aria-pressed={isSelected}
                  className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:focus-visible:ring-blue-400 ${
                    isSelected
                      ? 'bg-primary text-white shadow-sm dark:bg-blue-600'
                      : 'text-slate-700 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-slate-700/80'
                  }`}
                >
                  <span>{MARKET_META[m.market].shortLabel}</span>
                  {isValue && (
                    <span
                      aria-label="Positive EV"
                      className={`h-1.5 w-1.5 rounded-full ${
                        isSelected ? 'bg-emerald-300' : 'bg-emerald-500'
                      }`}
                    />
                  )}
                </button>
              );
            })}

            <button
              type="button"
              onClick={handleNext}
              aria-label="Next market"
              title="Next market"
              className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md text-slate-700 transition-colors hover:bg-slate-200/80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:text-slate-300 dark:hover:bg-slate-700"
            >
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {/* Signal Callout Pill */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
        {current.signal === 'VALUE' && current.recommended_outcome ? (
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-900 dark:border-emerald-800/80 dark:bg-emerald-950/60 dark:text-emerald-300">
            <TrendingUp className="h-4 w-4 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
            VALUE SIGNAL: {outcomeName(current.recommended_outcome)} (
            {((current.recommended_ev ?? 0) * 100).toFixed(1)}% EV ·{' '}
            {((current.recommended_adjusted_stake ?? current.recommended_stake ?? 0) * 100).toFixed(2)}%
            {isExposureCapped ? ' capped stake' : ' bankroll'})
          </div>
        ) : (
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-100 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
            <MinusCircle className="h-4 w-4 text-slate-600 dark:text-slate-400" aria-hidden="true" />
            PASS — No option in {activeMeta.shortLabel} clears {(current.ev_threshold * 100).toFixed(1)}% EV
          </div>
        )}

        {hasMultiple && (
          <span className="font-mono text-xs text-slate-600 tabular-nums dark:text-slate-400">
            Market {safeIndex + 1} of {availableMarkets.length}
          </span>
        )}
      </div>

      {/* EV & Risk Table */}
      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[680px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:border-slate-800 dark:text-slate-400">
              <th className="py-2 pr-3">Outcome</th>
              <th className="px-2 py-2 text-right">Odds</th>
              <th className="px-2 py-2 text-right">Model</th>
              <th className="px-2 py-2 text-right">De-Vig Mkt</th>
              <th className="px-2 py-2 text-right">Edge</th>
              <th className="px-2 py-2 text-right">EV</th>
              <th className="px-2 py-2 text-right" title="1-unit return standard deviation">
                Std Dev
              </th>
              <th className="px-2 py-2 text-center">Risk</th>
              <th className="py-2 pl-2 text-right">
                {isExposureCapped ? 'Capped Stake' : 'Stake'}
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 font-mono text-xs tabular-nums dark:divide-slate-800">
            {current.rows.map((row) => {
              const isRec = current.signal === 'VALUE' && current.recommended_outcome === row.outcome;
              return (
                <tr
                  key={row.outcome}
                  className={
                    isRec
                      ? 'bg-emerald-50/70 font-semibold dark:bg-emerald-950/45'
                      : 'hover:bg-slate-50 dark:hover:bg-slate-800/60'
                  }
                >
                  <td className="py-2.5 pr-3 font-sans text-sm font-medium text-slate-900 dark:text-slate-100">
                    {outcomeName(row.outcome)}
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-900 dark:text-slate-100">
                    {row.decimal_odds.toFixed(2)}
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-900 dark:text-slate-100">
                    {(row.model_prob * 100).toFixed(1)}%
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-700 dark:text-slate-300">
                    {(row.market_prob * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`px-2 py-2.5 text-right ${
                      row.edge > 0
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : 'text-rose-700 dark:text-rose-400'
                    }`}
                  >
                    {row.edge >= 0 ? '+' : ''}
                    {(row.edge * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`px-2 py-2.5 text-right font-semibold ${
                      row.ev > 0
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : 'text-rose-700 dark:text-rose-400'
                    }`}
                  >
                    {row.ev >= 0 ? '+' : ''}
                    {(row.ev * 100).toFixed(1)}%
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-700 dark:text-slate-300">
                    {row.return_std_dev.toFixed(2)}u
                  </td>
                  <td className="px-2 py-2.5 text-center">
                    <RiskBadge tier={row.risk_tier} lossProb={row.loss_prob} />
                  </td>
                  <td className="py-2.5 pl-2 text-right text-slate-900 dark:text-slate-100">
                    {(row.adjusted_stake * 100).toFixed(2)}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Same-Match Correlation & Combined Exposure Banner */}
      {bundle.correlation_notice && (
        <div className="mt-4 flex items-start gap-2 rounded-lg border border-blue-200 bg-blue-50/70 p-3 text-xs text-blue-950 dark:border-blue-800/70 dark:bg-blue-950/40 dark:text-blue-100">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-primary dark:text-blue-400" aria-hidden="true" />
          <div>
            <p className="font-semibold">
              Same-Match Combined Exposure:{' '}
              <span className="font-mono tabular-nums">
                {(bundle.combined_raw_stake * 100).toFixed(2)}% raw →{' '}
                {(bundle.combined_capped_stake * 100).toFixed(2)}% capped
              </span>
            </p>
            <p className="mt-0.5">{bundle.correlation_notice}</p>
          </div>
        </div>
      )}

      {/* Stats-Only Model Limitation Reminder */}
      <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-100">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700 dark:text-amber-400" aria-hidden="true" />
        <p>
          <strong>Important context:</strong> This ensemble uses historical results and box-score
          statistics only. It does <strong>not</strong> see late-breaking injuries, suspensions,
          starting XI rotation, or cup fatigue. Large EV disagreements with sharp bookmakers often
          reflect team news not yet in match stats—always verify lineups before acting on a signal.
        </p>
      </div>

      <p className="mt-2 flex items-center gap-1 text-[11px] text-slate-500 dark:text-slate-400">
        <Info className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        Risk tiers reflect win-probability volatility (LOW ≥ 55%, MODERATE 35–55%, HIGH &lt; 35%); Std Dev is 1-unit payout volatility.
      </p>
    </section>
  );
}
