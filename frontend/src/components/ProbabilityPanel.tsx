import { Layers } from 'lucide-react';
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

import type { PredictResponse } from '../types/api';

interface ProbabilityPanelProps {
  data: PredictResponse;
}

export function ProbabilityPanel({ data }: ProbabilityPanelProps) {
  const { home_team, away_team } = data.matchup;
  const { probs, fair_odds, components } = data.forecast;

  const hPct = probs.H * 100;
  const dPct = probs.D * 100;
  const aPct = probs.A * 100;

  const chartData = [
    {
      model: 'Ensemble',
      Home: Number((probs.H * 100).toFixed(1)),
      Draw: Number((probs.D * 100).toFixed(1)),
      Away: Number((probs.A * 100).toFixed(1)),
    },
    {
      model: 'Dixon-Coles',
      Home: Number((components.dixon_coles.H * 100).toFixed(1)),
      Draw: Number((components.dixon_coles.D * 100).toFixed(1)),
      Away: Number((components.dixon_coles.A * 100).toFixed(1)),
    },
    {
      model: 'LogReg',
      Home: Number((components.logistic_regression.H * 100).toFixed(1)),
      Draw: Number((components.logistic_regression.D * 100).toFixed(1)),
      Away: Number((components.logistic_regression.A * 100).toFixed(1)),
    },
    {
      model: 'XGBoost',
      Home: Number((components.xgboost.H * 100).toFixed(1)),
      Draw: Number((components.xgboost.D * 100).toFixed(1)),
      Away: Number((components.xgboost.A * 100).toFixed(1)),
    },
  ];

  return (
    <section
      aria-label="Calibrated match probabilities"
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-primary" aria-hidden="true" />
          <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-heading">
            Calibrated 1X2 Forecast
          </h2>
        </div>
        <span className="font-mono text-xs text-slate-600 tabular-nums">
          Season {data.matchup.season_id} · {data.matchup.match_date}
        </span>
      </div>

      {/* Stacked 1X2 Probability Bar */}
      <div
        className="flex h-10 w-full overflow-hidden rounded-lg border border-slate-200 font-mono text-xs font-semibold tabular-nums"
        role="img"
        aria-label={`Forecast probabilities: ${home_team} win ${hPct.toFixed(1)}%, Draw ${dPct.toFixed(1)}%, ${away_team} win ${aPct.toFixed(1)}%`}
      >
        <div
          style={{ width: `${hPct}%` }}
          className="flex items-center justify-center bg-primary text-white transition-all duration-200"
        >
          {hPct >= 11 && `${hPct.toFixed(1)}%`}
        </div>
        <div
          style={{ width: `${dPct}%` }}
          className="flex items-center justify-center bg-accent text-slate-950 transition-all duration-200"
        >
          {dPct >= 11 && `${dPct.toFixed(1)}%`}
        </div>
        <div
          style={{ width: `${aPct}%` }}
          className="flex items-center justify-center bg-secondary text-white transition-all duration-200"
        >
          {aPct >= 11 && `${aPct.toFixed(1)}%`}
        </div>
      </div>

      {/* 3 KPI Outcome Tiles with Break-Even Fair Odds */}
      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-lg border border-blue-200 bg-blue-50/60 p-3">
          <div className="text-xs font-semibold text-primary">{home_team} Win (H)</div>
          <div className="mt-1 font-mono text-2xl font-bold text-heading tabular-nums">
            {hPct.toFixed(1)}%
          </div>
          <div className="mt-0.5 font-mono text-xs text-slate-600 tabular-nums">
            Fair odds: <span className="font-semibold text-slate-900">{fair_odds.H.toFixed(2)}</span>
          </div>
        </div>

        <div className="rounded-lg border border-amber-200 bg-amber-50/60 p-3">
          <div className="text-xs font-semibold text-amber-900">Draw (D)</div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
            {dPct.toFixed(1)}%
          </div>
          <div className="mt-0.5 font-mono text-xs text-slate-600 tabular-nums">
            Fair odds: <span className="font-semibold text-slate-900">{fair_odds.D.toFixed(2)}</span>
          </div>
        </div>

        <div className="rounded-lg border border-sky-200 bg-sky-50/60 p-3">
          <div className="text-xs font-semibold text-sky-900">{away_team} Win (A)</div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
            {aPct.toFixed(1)}%
          </div>
          <div className="mt-0.5 font-mono text-xs text-slate-600 tabular-nums">
            Fair odds: <span className="font-semibold text-slate-900">{fair_odds.A.toFixed(2)}</span>
          </div>
        </div>
      </div>

      {/* Base Model Breakdown Bar Chart */}
      <div className="mt-5 border-t border-slate-100 pt-4">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
          Base Model Agreement (%)
        </h3>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 4, right: 16, left: 10, bottom: 4 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis
                type="number"
                domain={[0, 100]}
                unit="%"
                tick={{ fontSize: 11, fill: '#475569' }}
              />
              <YAxis
                type="category"
                dataKey="model"
                width={84}
                tick={{ fontSize: 12, fill: '#0F172A', fontFamily: 'Fira Code' }}
              />
              <Tooltip
                formatter={(val: number) => [`${val.toFixed(1)}%`, '']}
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  borderColor: '#CBD5E1',
                  borderRadius: '8px',
                  fontSize: '12px',
                  fontFamily: 'Fira Code',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="Home" name={`${home_team} (H)`} fill="#1E40AF" radius={[0, 3, 3, 0]} />
              <Bar dataKey="Draw" name="Draw (D)" fill="#F59E0B" radius={[0, 3, 3, 0]} />
              <Bar dataKey="Away" name={`${away_team} (A)`} fill="#3B82F6" radius={[0, 3, 3, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
