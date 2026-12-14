import React, { useState } from 'react';

interface WaterfallLatencies {
  embedMs: number;
  retrieveMs: number;
  rerankMs: number;
  ttftMs: number;
  generateMs?: number;
  totalMs: number;
}

interface ProportionalWaterfallBarProps {
  latencies: WaterfallLatencies | null;
}

function formatMs(ms: number): string {
  if (ms > 0 && ms < 10) return `${ms.toFixed(1)}ms`;
  return `${Math.round(ms)}ms`;
}

export function ProportionalWaterfallBar({ latencies }: ProportionalWaterfallBarProps) {
  const [hoveredStage, setHoveredStage] = useState<string | null>(null);

  const stages = [
    {
      id: 'embed',
      label: 'Embed',
      ms: latencies?.embedMs ?? 0,
      barClass: 'bg-amber-500',
      dotClass: 'bg-amber-500',
      textClass: 'text-amber-600 dark:text-amber-400',
    },
    {
      id: 'retrieve',
      label: 'Retrieve',
      ms: latencies?.retrieveMs ?? 0,
      barClass: 'bg-emerald-500',
      dotClass: 'bg-emerald-500',
      textClass: 'text-emerald-600 dark:text-emerald-400',
    },
    {
      id: 'rerank',
      label: 'Rerank',
      ms: latencies?.rerankMs ?? 0,
      barClass: 'bg-orange-400',
      dotClass: 'bg-orange-400',
      textClass: 'text-orange-600 dark:text-orange-300',
    },
    {
      id: 'ttft',
      label: 'TTFT',
      ms: latencies?.ttftMs ?? 0,
      barClass: 'bg-sky-400',
      dotClass: 'bg-sky-400',
      textClass: 'text-sky-600 dark:text-sky-400',
    },
  ];

  const sumMeasured = stages.reduce((acc, s) => acc + Math.max(0, s.ms), 0);
  const denom = Math.max(sumMeasured, 1);

  return (
    <div className="inset-well rounded-xl p-3.5">
      {/* Proportional stacked bar */}
      <div className="mb-3">
        <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] tabular-nums text-zinc-500 dark:text-zinc-400">
          <span>Proportional Pipeline Split</span>
          <span>
            {latencies ? `Total ${formatMs(latencies.totalMs)}` : 'No active trace'}
          </span>
        </div>

        <div
          className="flex h-2.5 w-full overflow-hidden rounded-full bg-zinc-200/80 p-[1px] dark:bg-white/[0.06]"
          role="img"
          aria-label="Proportional stage latency bar"
        >
          {latencies && sumMeasured > 0 ? (
            stages.map((stage) => {
              const pct = (Math.max(0, stage.ms) / denom) * 100;
              if (pct <= 0) return null;
              const isDimmed = hoveredStage !== null && hoveredStage !== stage.id;
              return (
                <div
                  key={stage.id}
                  onMouseEnter={() => setHoveredStage(stage.id)}
                  onMouseLeave={() => setHoveredStage(null)}
                  title={`${stage.label}: ${formatMs(stage.ms)} (${pct.toFixed(1)}%)`}
                  style={{ width: `${Math.max(pct, 2)}%` }}
                  className={`h-full first:rounded-l-full last:rounded-r-full transition-opacity duration-150 ${stage.barClass} ${
                    isDimmed ? 'opacity-30' : 'opacity-100'
                  }`}
                />
              );
            })
          ) : (
            <div className="h-full w-full rounded-full bg-zinc-300/40 dark:bg-white/[0.04]" />
          )}
        </div>
      </div>

      {/* Stage timing rows with proportional % share */}
      <div className="space-y-1.5">
        {stages.map((stage) => {
          const sharePct = latencies && sumMeasured > 0 ? (stage.ms / denom) * 100 : 0;
          const isHovered = hoveredStage === stage.id;
          return (
            <div
              key={stage.id}
              onMouseEnter={() => setHoveredStage(stage.id)}
              onMouseLeave={() => setHoveredStage(null)}
              className={`grid grid-cols-[72px_1fr_46px_54px] items-center gap-2 rounded-md px-1.5 py-1 transition-colors ${
                isHovered ? 'bg-zinc-200/60 dark:bg-white/[0.05]' : ''
              }`}
            >
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-zinc-600 dark:text-zinc-300">
                <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${stage.dotClass}`} aria-hidden="true" />
                {stage.label}
              </span>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-200/70 dark:bg-white/[0.06]">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${stage.barClass}`}
                  style={{ width: `${latencies ? Math.max(stage.ms > 0 ? 3 : 0, sharePct) : 0}%` }}
                />
              </div>
              <span className="text-right font-mono text-[10px] tabular-nums text-zinc-400 dark:text-zinc-500">
                {latencies && sumMeasured > 0 ? `${Math.round(sharePct)}%` : '—'}
              </span>
              <span
                className={`text-right font-mono text-[11px] font-medium tabular-nums ${
                  latencies && stage.ms > 0 ? stage.textClass : 'text-zinc-400 dark:text-zinc-600'
                }`}
              >
                {latencies ? formatMs(stage.ms) : '—'}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
