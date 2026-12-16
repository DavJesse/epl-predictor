import { Activity, BarChart3, Database, Moon, ShieldCheck, Sun } from 'lucide-react';

import brandLogo from '../assets/logos/half_logo_navbar.png';
import type { ThemeMode } from '../hooks/useTheme';
import type { HealthResponse } from '../types/api';

export type ActiveTab = 'predict' | 'benchmarks';

interface NavbarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  health: HealthResponse | null;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

export function Navbar({
  activeTab,
  onSelectTab,
  health,
  theme,
  onToggleTheme,
}: NavbarProps) {
  const isDark = theme === 'dark';

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900/95">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <img
            src={brandLogo}
            alt="EPL Match Predictor logo"
            width={36}
            height={36}
            className="h-9 w-9 shrink-0 rounded-full object-contain"
          />
          <div>
            <h1 className="font-mono text-base font-bold tracking-tight text-heading dark:text-slate-100 sm:text-lg">
              EPL Match Predictor
            </h1>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Dixon-Coles · Regularized LogReg · XGBoost Ensemble
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <nav
            aria-label="Primary sections"
            className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1 dark:border-slate-700 dark:bg-slate-800/80"
          >
            <button
              type="button"
              onClick={() => onSelectTab('predict')}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:focus-visible:ring-blue-400 ${
                activeTab === 'predict'
                  ? 'bg-primary text-white shadow-sm dark:bg-blue-600'
                  : 'text-slate-700 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-slate-700/80'
              }`}
            >
              <Activity className="h-4 w-4" aria-hidden="true" />
              Match Predictor
            </button>
            <button
              type="button"
              onClick={() => onSelectTab('benchmarks')}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:focus-visible:ring-blue-400 ${
                activeTab === 'benchmarks'
                  ? 'bg-primary text-white shadow-sm dark:bg-blue-600'
                  : 'text-slate-700 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-slate-700/80'
              }`}
            >
              <BarChart3 className="h-4 w-4" aria-hidden="true" />
              Benchmarks
            </button>
          </nav>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-pressed={isDark}
            aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
            title={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
            className="inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 transition-colors duration-150 hover:border-slate-300 hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-slate-600 dark:hover:bg-slate-700 dark:focus-visible:ring-blue-400"
          >
            {isDark ? (
              <>
                <Sun className="h-4 w-4 text-amber-400" aria-hidden="true" />
                <span className="hidden sm:inline">Light</span>
              </>
            ) : (
              <>
                <Moon className="h-4 w-4 text-primary" aria-hidden="true" />
                <span className="hidden sm:inline">Dark</span>
              </>
            )}
          </button>
        </div>

        {health && (
          <div className="hidden items-center gap-3 text-xs text-slate-600 dark:text-slate-300 xl:flex">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono tabular-nums dark:border-slate-700 dark:bg-slate-800">
              <Database className="h-3.5 w-3.5 text-primary dark:text-blue-400" aria-hidden="true" />
              {health.n_matches.toLocaleString()} matches · {health.latest_match_date}
            </span>
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-medium text-emerald-800 dark:border-emerald-800/80 dark:bg-emerald-950/60 dark:text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Zero Odds Features
            </span>
          </div>
        )}
      </div>
    </header>
  );
}
