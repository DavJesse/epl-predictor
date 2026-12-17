import { Award, CheckCircle2, Database, Sliders } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import type { BenchmarksResponse } from '../types/api';

interface BenchmarksViewProps {
  data: BenchmarksResponse;
  isDark: boolean;
}

export function BenchmarksView({ data, isDark }: BenchmarksViewProps) {
  const allRows = [data.ensemble, ...data.market_benchmarks];

  const chartData = allRows.map((row) => ({
    name: row.name
      .replace(' (AvgH/D/A)', '')
      .replace(' (AvgCH/D/A)', '')
      .replace(' (B365H/D/A)', '')
      .replace(' (PSH/D/A)', ''),
    'Log-Loss': Number(row.log_loss.toFixed(4)),
    RPS: Number(row.rps.toFixed(4)),
  }));

  const gridStroke = isDark ? '#334155' : '#E2E8F0';
  const axisColor = isDark ? '#94A3B8' : '#475569';
  const xAxisColor = isDark ? '#CBD5E1' : '#334155';
  const logLossFill = isDark ? '#3B82F6' : '#1E40AF';
  const rpsFill = isDark ? '#FBBF24' : '#F59E0B';

  return (
    <div className="space-y-5">
      {/* Model Metadata KPI Strip */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            <Database className="h-3.5 w-3.5 text-primary dark:text-blue-400" aria-hidden="true" />
            Training Corpus
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-heading tabular-nums dark:text-slate-100">
            {data.n_train_matches.toLocaleString()}
          </div>
          <div className="text-xs text-slate-600 dark:text-slate-400">
            {data.seasons_covered.length} seasons · Latest: {data.latest_match_date}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            <Award className="h-3.5 w-3.5 text-primary dark:text-blue-400" aria-hidden="true" />
            Walk-Forward Log-Loss
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-heading tabular-nums dark:text-slate-100">
            {data.ensemble.log_loss.toFixed(4)}
          </div>
          <div className="text-xs text-slate-600 dark:text-slate-400">
            RPS: {data.ensemble.rps.toFixed(4)} · ECE: {data.ensemble.ece.toFixed(4)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            <Sliders className="h-3.5 w-3.5 text-primary dark:text-blue-400" aria-hidden="true" />
            Learned Blend Weights
          </div>
          <div className="mt-1 font-mono text-sm font-bold text-slate-900 tabular-nums dark:text-slate-100">
            DC {(data.blend_weights.dixon_coles * 100).toFixed(0)}% · LR{' '}
            {(data.blend_weights.logistic_regression * 100).toFixed(0)}% · XGB{' '}
            {(data.blend_weights.xgboost * 100).toFixed(0)}%
          </div>
          <div className="mt-1 text-xs text-slate-600 dark:text-slate-400">
            Calibration Temp:{' '}
            <span className="font-mono">{data.blend_weights.temperature.toFixed(3)}</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
            Leak-Free Guarantees
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums dark:text-slate-100">
            {data.feature_count} features
          </div>
          <div className="text-xs text-slate-600 dark:text-slate-400">
            Strict chronological splits · Pure JSON artifacts
          </div>
        </div>
      </section>

      {/* Walk-Forward Metrics Table */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900 sm:p-5">
        <div className="mb-3">
          <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading dark:text-blue-300">
            Walk-Forward Evaluation vs. De-Vigged Bookmaker Odds
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Lower Log-Loss, RPS, Brier, and ECE indicate better probabilistic calibration. Actual
            holdout draw rate:{' '}
            <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
              {(data.ensemble.actual_draw_rate * 100).toFixed(1)}%
            </span>
            .
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:border-slate-800 dark:text-slate-400">
                <th className="py-2 pr-3">Model / Benchmark</th>
                <th className="px-2 py-2 text-right">Matches</th>
                <th className="px-2 py-2 text-right">Accuracy ↑</th>
                <th className="px-2 py-2 text-right">Log-Loss ↓</th>
                <th className="px-2 py-2 text-right">RPS ↓</th>
                <th className="px-2 py-2 text-right">Brier ↓</th>
                <th className="px-2 py-2 text-right">ECE ↓</th>
                <th className="py-2 pl-2 text-right">Mean Draw %</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono text-xs tabular-nums dark:divide-slate-800">
              {allRows.map((row, idx) => (
                <tr
                  key={row.name}
                  className={
                    idx === 0
                      ? 'bg-blue-50/70 font-semibold text-heading dark:bg-blue-950/50 dark:text-blue-200'
                      : 'text-slate-800 hover:bg-slate-50 dark:text-slate-200 dark:hover:bg-slate-800/60'
                  }
                >
                  <td className="py-2.5 pr-3 font-sans text-sm font-medium text-slate-900 dark:text-slate-100">
                    {row.name}
                  </td>
                  <td className="px-2 py-2.5 text-right">{row.n_matches}</td>
                  <td className="px-2 py-2.5 text-right">{(row.accuracy * 100).toFixed(2)}%</td>
                  <td className="px-2 py-2.5 text-right">{row.log_loss.toFixed(4)}</td>
                  <td className="px-2 py-2.5 text-right">{row.rps.toFixed(4)}</td>
                  <td className="px-2 py-2.5 text-right">{row.brier.toFixed(4)}</td>
                  <td className="px-2 py-2.5 text-right">{row.ece.toFixed(4)}</td>
                  <td className="py-2.5 pl-2 text-right">
                    {(row.mean_pred_draw_prob * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Goal-Market Calibration Table (Over/Under 2.5 & BTTS) */}
      {data.goal_market_benchmarks && (
        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900 sm:p-5">
          <div className="mb-3">
            <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading dark:text-blue-300">
              Walk-Forward Goal-Market Calibration (Over/Under 2.5 &amp; BTTS)
            </h2>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Binary probabilistic evaluation of Dixon-Coles goal markets against de-vigged
              Over/Under 2.5 bookmaker odds across the same walk-forward holdout window.
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[600px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-2 pr-3">Goal Market / Benchmark</th>
                  <th className="px-2 py-2 text-right">Matches</th>
                  <th className="px-2 py-2 text-right">Accuracy ↑</th>
                  <th className="px-2 py-2 text-right">Log-Loss ↓</th>
                  <th className="px-2 py-2 text-right">Brier ↓</th>
                  <th className="px-2 py-2 text-right">ECE ↓</th>
                  <th className="px-2 py-2 text-right">Pred %</th>
                  <th className="py-2 pl-2 text-right">Actual %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-xs tabular-nums dark:divide-slate-800">
                {[
                  data.goal_market_benchmarks.over_under_2_5.dixon_coles,
                  ...data.goal_market_benchmarks.over_under_2_5.market_benchmarks,
                  data.goal_market_benchmarks.btts.dixon_coles,
                ].map((row) => {
                  const isModel = row.name.startsWith('Dixon-Coles');
                  return (
                    <tr
                      key={row.name}
                      className={
                        isModel
                          ? 'bg-blue-50/70 font-semibold text-heading dark:bg-blue-950/50 dark:text-blue-200'
                          : 'text-slate-800 hover:bg-slate-50 dark:text-slate-200 dark:hover:bg-slate-800/60'
                      }
                    >
                      <td className="py-2.5 pr-3 font-sans text-sm font-medium text-slate-900 dark:text-slate-100">
                        {row.name}
                      </td>
                      <td className="px-2 py-2.5 text-right">{row.n_matches}</td>
                      <td className="px-2 py-2.5 text-right">{(row.accuracy * 100).toFixed(2)}%</td>
                      <td className="px-2 py-2.5 text-right">{row.log_loss.toFixed(4)}</td>
                      <td className="px-2 py-2.5 text-right">{row.brier.toFixed(4)}</td>
                      <td className="px-2 py-2.5 text-right">{row.ece.toFixed(4)}</td>
                      <td className="px-2 py-2.5 text-right">
                        {(row.mean_pred_prob * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pl-2 text-right">
                        {(row.actual_rate * 100).toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Log-Loss Comparison Chart */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors duration-200 dark:border-slate-800 dark:bg-slate-900 sm:p-5">
        <h3 className="mb-2 font-mono text-sm font-semibold uppercase tracking-wider text-heading dark:text-blue-300">
          Probabilistic Error Comparison (Lower Is Better)
        </h3>
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
              <XAxis dataKey="name" tick={{ fontSize: 11, fill: xAxisColor }} />
              <YAxis tick={{ fontSize: 11, fill: axisColor }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: isDark ? '#0F172A' : '#FFFFFF',
                  borderColor: isDark ? '#334155' : '#CBD5E1',
                  color: isDark ? '#F8FAFC' : '#0F172A',
                  borderRadius: '8px',
                  fontSize: '12px',
                  fontFamily: 'Fira Code',
                }}
                labelStyle={{ color: isDark ? '#E2E8F0' : '#0F172A', fontWeight: 600 }}
              />
              <Legend wrapperStyle={{ fontSize: '12px', color: xAxisColor }} />
              <Bar dataKey="Log-Loss" fill={logLossFill} radius={[4, 4, 0, 0]} />
              <Bar dataKey="RPS" fill={rpsFill} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}
