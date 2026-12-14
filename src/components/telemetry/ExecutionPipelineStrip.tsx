import React from 'react';
import { Check, Loader2 } from 'lucide-react';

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
    <div className="studio-card rounded-xl p-3.5">
      {(subtitle || rightAction) && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          {subtitle ? (
            <span className="font-mono text-[11px] tabular-nums text-[#57534E] dark:text-zinc-400">
              {subtitle}
            </span>
          ) : (
            <span />
          )}
          {rightAction}
        </div>
      )}

      <ol
        className={`grid gap-2 ${
          stages.length >= 5
            ? 'grid-cols-2 sm:grid-cols-5'
            : stages.length === 4
              ? 'grid-cols-2 sm:grid-cols-4'
              : 'grid-cols-2 sm:grid-cols-3'
        }`}
      >
        {stages.map((stage, idx) => {
          const isActive = stage.status === 'active';
          const isDone = stage.status === 'done';
          const isError = stage.status === 'error';
          const isSkipped = stage.status === 'skipped';

          return (
            <li
              key={stage.id}
              className={`relative flex min-w-0 flex-col justify-between gap-1 rounded-lg border px-2.5 py-2 transition-all duration-200 ${
                isActive
                  ? 'animate-stage-glow border-[#C7D2FE] bg-[#EEF2FF] text-[#4338CA] dark:border-indigo-400/50 dark:bg-indigo-500/15 dark:text-indigo-200'
                  : isDone
                    ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46] dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300'
                    : isError
                      ? 'border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C] dark:border-rose-500/40 dark:bg-rose-500/12 dark:text-rose-300'
                      : isSkipped
                        ? 'border-[#E7E5E4] bg-[#F4F2ED]/60 text-[#78716C] dark:border-white/[0.06] dark:bg-white/[0.02] dark:text-zinc-600'
                        : 'border-[#E7E5E4] bg-[#FAF9F6] text-[#57534E] dark:border-white/[0.08] dark:bg-white/[0.02] dark:text-zinc-400'
              }`}
            >
              <div className="flex min-w-0 items-center gap-1.5">
                <span
                  className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full ${
                    isDone
                      ? 'bg-[#10B981] text-white'
                      : isActive
                        ? 'bg-[#6366F1] text-white'
                        : isError
                          ? 'bg-[#F43F5E] text-white'
                          : 'border border-[#D6D3D1] bg-white text-[#57534E] dark:border-zinc-700 dark:bg-transparent dark:text-zinc-400'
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
                <span className="truncate text-[11px] font-medium whitespace-nowrap">
                  {stage.label}
                </span>
              </div>

              <div className="pl-5 font-mono text-[10px] font-semibold tabular-nums opacity-85">
                {isSkipped
                  ? 'off'
                  : stage.latencyMs !== null && stage.latencyMs !== undefined
                    ? formatNodeMs(stage.latencyMs)
                    : isActive
                      ? 'running…'
                      : '—'}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
