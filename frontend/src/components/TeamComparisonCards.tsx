import { Clock, Home, Plane, Shield, Sparkles } from 'lucide-react';

import type { PredictResponse, TeamSnapshot } from '../types/api';

interface TeamComparisonCardsProps {
  data: PredictResponse;
}

function TeamCard({
  team,
  venue,
  restDays,
  eloDelta,
}: {
  team: TeamSnapshot;
  venue: 'HOME' | 'AWAY';
  restDays: number;
  eloDelta: number;
}) {
  const isHome = venue === 'HOME';
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-semibold ${
              isHome
                ? 'bg-blue-100 text-primary dark:bg-blue-950/80 dark:text-blue-300'
                : 'bg-sky-100 text-sky-800 dark:bg-sky-950/80 dark:text-sky-300'
            }`}
          >
            {isHome ? (
              <Home className="h-3 w-3" aria-hidden="true" />
            ) : (
              <Plane className="h-3 w-3" aria-hidden="true" />
            )}
            {venue}
          </span>
          <h3 className="font-mono text-base font-bold text-slate-900 dark:text-slate-100">
            {team.name}
          </h3>
          {team.is_promoted && (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-900 dark:bg-amber-950/70 dark:text-amber-300">
              <Sparkles className="h-3 w-3" aria-hidden="true" />
              Promoted
            </span>
          )}
        </div>
        <span className="inline-flex items-center gap-1 font-mono text-xs text-slate-600 tabular-nums dark:text-slate-400">
          <Clock className="h-3.5 w-3.5 text-slate-500 dark:text-slate-400" aria-hidden="true" />
          {Math.round(restDays)}d rest
        </span>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2">
        <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/80">
          <div className="text-[11px] font-medium uppercase tracking-wide text-slate-600 dark:text-slate-400">
            Elo Rating
          </div>
          <div className="mt-0.5 flex items-baseline gap-1.5">
            <span className="font-mono text-lg font-bold text-heading tabular-nums dark:text-slate-100">
              {team.elo.toFixed(1)}
            </span>
            <span
              className={`font-mono text-xs font-semibold tabular-nums ${
                eloDelta >= 0
                  ? 'text-emerald-700 dark:text-emerald-400'
                  : 'text-rose-700 dark:text-rose-400'
              }`}
            >
              {eloDelta >= 0 ? `+${eloDelta.toFixed(0)}` : eloDelta.toFixed(0)}
            </span>
          </div>
        </div>

        <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/80">
          <div className="text-[11px] font-medium uppercase tracking-wide text-slate-600 dark:text-slate-400">
            Recent Form
          </div>
          <div className="mt-0.5 font-mono text-lg font-bold text-slate-900 tabular-nums dark:text-slate-100">
            {team.points_short.toFixed(2)}
            <span className="ml-0.5 text-xs font-normal text-slate-600 dark:text-slate-400">
              pts/g
            </span>
          </div>
        </div>

        <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/80">
          <div className="flex items-center gap-1 text-[11px] font-medium uppercase tracking-wide text-slate-600 dark:text-slate-400">
            <Shield className="h-3 w-3" aria-hidden="true" />
            SOT (Long)
          </div>
          <div className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums dark:text-slate-100">
            {team.sot_for_long.toFixed(1)}F{' '}
            <span className="font-normal text-slate-400 dark:text-slate-500">/</span>{' '}
            {team.sot_ag_long.toFixed(1)}A
          </div>
        </div>
      </div>
    </div>
  );
}

export function TeamComparisonCards({ data }: TeamComparisonCardsProps) {
  const { home, away } = data.summaries;
  const eloDiff = home.elo - away.elo;

  return (
    <section aria-label="Team strength comparison" className="grid grid-cols-1 gap-4 md:grid-cols-2">
      <TeamCard
        team={home}
        venue="HOME"
        restDays={data.matchup.days_rest_home}
        eloDelta={eloDiff}
      />
      <TeamCard
        team={away}
        venue="AWAY"
        restDays={data.matchup.days_rest_away}
        eloDelta={-eloDiff}
      />
    </section>
  );
}
