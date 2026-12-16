import { Activity, BarChart3, Database, ShieldCheck } from 'lucide-react';

import type { HealthResponse } from '../types/api';

export type ActiveTab = 'predict' | 'benchmarks';

interface NavbarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  health: HealthResponse | null;
}

export function Navbar({ activeTab, onSelectTab, health }: NavbarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary text-white shadow-sm">
            <Activity className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-mono text-base font-bold tracking-tight text-heading sm:text-lg">
              EPL Match Predictor
            </h1>
            <p className="text-xs text-slate-600">
              Dixon-Coles · Regularized LogReg · XGBoost Ensemble
            </p>
          </div>
        </div>

        <nav
          aria-label="Primary sections"
          className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1"
        >
          <button
            type="button"
            onClick={() => onSelectTab('predict')}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
              activeTab === 'predict'
                ? 'bg-primary text-white shadow-sm'
                : 'text-slate-700 hover:bg-slate-200/70'
            }`}
          >
            <Activity className="h-4 w-4" aria-hidden="true" />
            Match Predictor
          </button>
          <button
            type="button"
            onClick={() => onSelectTab('benchmarks')}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
              activeTab === 'benchmarks'
                ? 'bg-primary text-white shadow-sm'
                : 'text-slate-700 hover:bg-slate-200/70'
            }`}
          >
            <BarChart3 className="h-4 w-4" aria-hidden="true" />
            Benchmarks
          </button>
        </nav>

        {health && (
          <div className="hidden items-center gap-3 text-xs text-slate-600 lg:flex">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono tabular-nums">
              <Database className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
              {health.n_matches.toLocaleString()} matches · {health.latest_match_date}
            </span>
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-medium text-emerald-800">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Zero Odds Features
            </span>
          </div>
        )}
      </div>
    </header>
  );
}
