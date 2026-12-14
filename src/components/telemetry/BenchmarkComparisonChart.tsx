import React from 'react';
import type { EvalRun } from '../../domain/schemas';

interface BenchmarkComparisonChartProps {
  runA: EvalRun;
  runB: EvalRun;
}

interface MetricRow {
  id: string;
  label: string;
  valA: number;
  valB: number;
  displayA: string;
  displayB: string;
  barPctA: number;
  barPctB: number;
  deltaText: string;
  isImprovement: boolean;
  isNeutral: boolean;
}

export function BenchmarkComparisonChart({ runA, runB }: BenchmarkComparisonChartProps) {
  const maxLatency = Math.max(runA.summary.latencyP95Ms, runB.summary.latencyP95Ms, 1);

  const buildPctRow = (id: string, label: string, a: number, b: number, asDecimal = false): MetricRow => {
    const diffPts = (b - a) * 100;
    const isNeutral = Math.abs(diffPts) < 0.05;
    return {
      id,
      label,
      valA: a,
      valB: b,
      displayA: asDecimal ? a.toFixed(3) : `${(a * 100).toFixed(1)}%`,
      displayB: asDecimal ? b.toFixed(3) : `${(b * 100).toFixed(1)}%`,
      barPctA: Math.max(2, Math.min(100, a * 100)),
      barPctB: Math.max(2, Math.min(100, b * 100)),
      deltaText: isNeutral ? '0.0%' : `${diffPts > 0 ? '+' : ''}${diffPts.toFixed(1)}%`,
      isImprovement: diffPts > 0,
      isNeutral,
    };
  };

  const latencyDiff = Math.round(runB.summary.latencyP95Ms - runA.summary.latencyP95Ms);
  const latencyNeutral = Math.abs(latencyDiff) < 2;

  const rows: MetricRow[] = [
    buildPctRow('hit', 'Hit Rate@K', runA.summary.hitRateAtK, runB.summary.hitRateAtK),
    buildPctRow('mrr', 'MRR', runA.summary.mrr, runB.summary.mrr, true),
    buildPctRow('ground', 'Groundedness', runA.summary.avgGroundedness, runB.summary.avgGroundedness),
    buildPctRow('abstain', 'Abstention Acc.', runA.summary.abstentionAccuracy, runB.summary.abstentionAccuracy),
    {
      id: 'p95',
      label: 'P95 Latency',
      valA: runA.summary.latencyP95Ms,
      valB: runB.summary.latencyP95Ms,
      displayA: `${runA.summary.latencyP95Ms}ms`,
      displayB: `${runB.summary.latencyP95Ms}ms`,
      barPctA: Math.max(4, Math.min(100, (runA.summary.latencyP95Ms / maxLatency) * 100)),
      barPctB: Math.max(4, Math.min(100, (runB.summary.latencyP95Ms / maxLatency) * 100)),
      deltaText: latencyNeutral ? '0ms' : `${latencyDiff > 0 ? '+' : ''}${latencyDiff}ms`,
      // Lower latency is better!
      isImprovement: latencyDiff < 0,
      isNeutral: latencyNeutral,
    },
  ];

  return (
    <div className="inset-well rounded-xl p-4">
      {/* Legend */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-[#E6E4DD] pb-3 text-xs dark:border-white/[0.07]">
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-sm bg-sky-400" aria-hidden="true" />
            <span className="font-medium text-zinc-700 dark:text-zinc-300">
              Strategy A:{' '}
              <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                {runA.strategy.chunkingStrategy} · {runA.strategy.retrievalMode}
                {runA.strategy.useReranker ? ' + rerank' : ''}
              </span>
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-sm bg-amber-500" aria-hidden="true" />
            <span className="font-medium text-zinc-900 dark:text-zinc-100">
              Strategy B:{' '}
              <span className="font-mono text-[11px] text-amber-600 dark:text-amber-400">
                {runB.strategy.chunkingStrategy} · {runB.strategy.retrievalMode}
                {runB.strategy.useReranker ? ' + rerank' : ''}
              </span>
            </span>
          </div>
        </div>
        <span className="font-mono text-[10px] text-zinc-500">Delta = Strategy B vs. A</span>
      </div>

      {/* Horizontal Paired Comparison Bars */}
      <div className="space-y-3.5">
        {rows.map((row) => (
          <div
            key={row.id}
            className="grid grid-cols-1 items-center gap-2 sm:grid-cols-[130px_1fr_84px]"
          >
            <div className="text-xs font-medium text-zinc-700 dark:text-zinc-300">
              {row.label}
            </div>

            <div className="space-y-1.5">
              {/* Strategy A Bar */}
              <div className="grid grid-cols-[18px_1fr_58px] items-center gap-2">
                <span className="font-mono text-[10px] font-semibold text-sky-600 dark:text-sky-400">
                  A
                </span>
                <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200/80 dark:bg-white/[0.06]">
                  <div
                    className="h-full rounded-full bg-sky-400/90 transition-all duration-300"
                    style={{ width: `${row.barPctA}%` }}
                  />
                </div>
                <span className="text-right font-mono text-[11px] tabular-nums text-zinc-600 dark:text-zinc-400">
                  {row.displayA}
                </span>
              </div>

              {/* Strategy B Bar */}
              <div className="grid grid-cols-[18px_1fr_58px] items-center gap-2">
                <span className="font-mono text-[10px] font-semibold text-amber-600 dark:text-amber-400">
                  B
                </span>
                <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200/80 dark:bg-white/[0.06]">
                  <div
                    className="h-full rounded-full bg-amber-500 transition-all duration-300"
                    style={{ width: `${row.barPctB}%` }}
                  />
                </div>
                <span className="text-right font-mono text-[11px] font-semibold tabular-nums text-zinc-900 dark:text-zinc-100">
                  {row.displayB}
                </span>
              </div>
            </div>

            <div className="flex sm:justify-end">
              <span
                className={`inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums ${
                  row.isNeutral
                    ? 'border-[#E6E4DD] bg-white text-zinc-500 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-400'
                    : row.isImprovement
                      ? 'border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300'
                      : 'border-rose-500/35 bg-rose-500/12 text-rose-700 dark:text-rose-300'
                }`}
              >
                {row.deltaText}
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
