import React from 'react';
import { Check, ChevronRight, Loader2 } from 'lucide-react';

export interface PipelineStageNode {
  id: string;
  label: string;
  status: 'pending' | 'active' | 'done' | 'skipped' | 'error';
  latencyMs?: number | null;
}

interface ExecutionPipelineStripProps {
  stages: PipelineStageNode[];
  subtitle?: string;
  rightAction?: React.ReactNode;
}

function formatNodeMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return '';
  if (ms > 0 && ms < 10) return `${ms.toFixed(1)}ms`;
  return `${Math.round(ms)}ms`;
}

export function ExecutionPipelineStrip({
  stages,
  subtitle,
  rightAction,
}: ExecutionPipelineStripProps) {
  return (
    <div className="glass-panel rounded-xl p-3.5">
      {(subtitle || rightAction) && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          {subtitle ? (
            <span className="font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
              {subtitle}
            </span>
          ) : (
            <span />
          )}
          {rightAction}
        </div>
      )}

      <ol className="flex flex-wrap items-center gap-1.5">
        {stages.map((stage, idx) => {
          const isActive = stage.status === 'active';
          const isDone = stage.status === 'done';
          const isError = stage.status === 'error';
          const isSkipped = stage.status === 'skipped';

          return (
            <React.Fragment key={stage.id}>
              <li
                className={`relative flex min-w-fit flex-1 items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 transition-all duration-200 ${
                  isActive
                    ? 'animate-stage-glow border-amber-500/60 bg-amber-500/10 text-amber-800 dark:border-amber-400/50 dark:bg-amber-500/12 dark:text-amber-200'
                    : isDone
                      ? 'border-emerald-500/35 bg-emerald-500/[0.07] text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300'
                      : isError
                        ? 'border-rose-500/45 bg-rose-500/10 text-rose-700 dark:text-rose-300'
                        : isSkipped
                          ? 'border-[#E6E4DD] bg-zinc-50/60 text-zinc-400 dark:border-white/[0.06] dark:bg-white/[0.02] dark:text-zinc-600'
                          : 'border-[#E6E4DD] bg-white/60 text-zinc-500 dark:border-white/[0.06] dark:bg-white/[0.02] dark:text-zinc-500'
                }`}
              >
                <div className="flex items-center gap-1.5">
                  <span
                    className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full ${
                      isDone
                        ? 'bg-emerald-500 text-zinc-950'
                        : isActive
                          ? 'bg-amber-500/20 text-amber-600 dark:text-amber-300'
                          : isError
                            ? 'bg-rose-500/20 text-rose-500'
                            : 'border border-zinc-300 dark:border-zinc-700'
                    }`}
                    aria-hidden="true"
                  >
                    {isDone ? (
                      <Check className="h-2.5 w-2.5 stroke-[3]" />
                    ) : isActive ? (
                      <Loader2 className="h-2.5 w-2.5 animate-spin" />
                    ) : (
                      <span className="font-mono text-[9px] tabular-nums">{idx + 1}</span>
                    )}
                  </span>
                  <span className="text-[11px] font-medium whitespace-nowrap">
                    {stage.label}
                  </span>
                </div>

                {stage.latencyMs !== null && stage.latencyMs !== undefined && !isSkipped && (
                  <span className="shrink-0 font-mono text-[10px] font-medium tabular-nums opacity-85">
                    {formatNodeMs(stage.latencyMs)}
                  </span>
                )}
                {isSkipped && (
                  <span className="shrink-0 font-mono text-[10px] opacity-60">off</span>
                )}
              </li>

              {idx < stages.length - 1 && (
                <ChevronRight
                  className={`hidden h-3 w-3 shrink-0 xl:block ${
                    isDone ? 'text-emerald-500/70' : 'text-zinc-300 dark:text-zinc-700'
                  }`}
                  aria-hidden="true"
                />
              )}
            </React.Fragment>
          );
        })}
      </ol>
    </div>
  );
}
