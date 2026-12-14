import React, { useMemo, useState } from 'react';
import type { StageLatencies } from '../../domain/schemas';
import {
  buildLatencyDonutSegments,
  clampTooltipPosition,
  formatLatencyMs,
  type LatencyStageId,
} from './traceChartMath';

interface LatencyDonutWaterfallProps {
  latencies: StageLatencies | null;
}

const RING_SIZE = 132;
const RING_CENTER = RING_SIZE / 2;
const RING_RADIUS = 52;
const RING_STROKE = 11;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

export function LatencyDonutWaterfall({ latencies }: LatencyDonutWaterfallProps) {
  const [hoveredId, setHoveredId] = useState<LatencyStageId | null>(null);
  const [tooltipPos, setTooltipPos] = useState<{ left: number; top: number } | null>(null);

  const { segments, sumMeasuredMs } = useMemo(
    () => buildLatencyDonutSegments(latencies, RING_CIRCUMFERENCE),
    [latencies]
  );

  const activeSegment = hoveredId ? segments.find((s) => s.id === hoveredId) ?? null : null;

  const handlePointerMove = (stageId: LatencyStageId, e: React.MouseEvent) => {
    setHoveredId(stageId);
    const coords = clampTooltipPosition(
      e.clientX,
      e.clientY,
      196,
      78,
      window.innerWidth,
      window.innerHeight
    );
    setTooltipPos({ left: coords.left, top: coords.top });
  };

  const handleLeave = () => {
    setHoveredId(null);
    setTooltipPos(null);
  };

  return (
    <div className="studio-card rounded-xl p-3.5">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        {/* Responsive SVG Pastel Donut Ring */}
        <div className="relative mx-auto w-[108px] shrink-0 sm:mx-0">
          <svg
            viewBox={`0 0 ${RING_SIZE} ${RING_SIZE}`}
            className="h-[108px] w-[108px] overflow-visible"
            role="img"
            aria-label={
              latencies
                ? `Proportional latency donut totaling ${formatLatencyMs(latencies.totalMs)}`
                : 'Latency breakdown waiting for query trace'
            }
          >
            {/* Base track */}
            <circle
              cx={RING_CENTER}
              cy={RING_CENTER}
              r={RING_RADIUS}
              fill="none"
              stroke="currentColor"
              strokeWidth={RING_STROKE}
              className="text-[#F4F2ED] dark:text-white/[0.06]"
            />

            {/* Live proportional pastel arcs */}
            {latencies && sumMeasuredMs > 0 && (
              <g transform={`rotate(-90 ${RING_CENTER} ${RING_CENTER})`}>
                {segments.map((seg) => {
                  if (seg.ms <= 0 || seg.dashLength <= 0.1) return null;
                  const isHovered = hoveredId === seg.id;
                  const isDimmed = hoveredId !== null && !isHovered;
                  const gap = segments.filter((s) => s.ms > 0).length > 1 ? 1.8 : 0;
                  const visibleArc = Math.max(1.5, seg.dashLength - gap);

                  return (
                    <circle
                      key={seg.id}
                      cx={RING_CENTER}
                      cy={RING_CENTER}
                      r={RING_RADIUS}
                      fill="none"
                      stroke={seg.stroke}
                      strokeWidth={isHovered ? RING_STROKE + 2.5 : RING_STROKE}
                      strokeDasharray={`${visibleArc} ${RING_CIRCUMFERENCE}`}
                      strokeDashoffset={seg.dashOffset}
                      strokeLinecap="butt"
                      onMouseMove={(e) => handlePointerMove(seg.id, e)}
                      onMouseLeave={handleLeave}
                      className="cursor-pointer transition-all duration-150"
                      style={{ opacity: isDimmed ? 0.3 : 1 }}
                    />
                  );
                })}
              </g>
            )}
          </svg>

          {/* Center dynamic readout */}
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center px-3 text-center">
            {activeSegment && latencies ? (
              <>
                <span className="font-mono text-xs font-semibold tabular-nums text-[#1C1917] dark:text-zinc-100">
                  {formatLatencyMs(activeSegment.ms)}
                </span>
                <span className="mt-0.5 font-mono text-[9.5px] font-medium tabular-nums text-[#57534E] dark:text-zinc-400">
                  {activeSegment.shortLabel} {Math.round(activeSegment.pct)}%
                </span>
              </>
            ) : latencies ? (
              <>
                <span className="font-mono text-xs font-semibold tabular-nums text-[#1C1917] dark:text-zinc-100">
                  {formatLatencyMs(latencies.totalMs)}
                </span>
                <span className="mt-0.5 font-mono text-[9.5px] text-[#57534E] dark:text-zinc-400">
                  total
                </span>
              </>
            ) : (
              <span className="font-mono text-[10px] leading-tight text-[#78716C] dark:text-zinc-500">
                No trace
              </span>
            )}
          </div>
        </div>

        {/* Horizontal Stage Waterfall */}
        <div className="min-w-0 flex-1 space-y-1">
          {segments.map((seg) => {
            const isHovered = hoveredId === seg.id;
            const barWidth =
              latencies && sumMeasuredMs > 0
                ? seg.ms > 0
                  ? Math.max(4, seg.pct)
                  : 0
                : 0;

            return (
              <div
                key={seg.id}
                onMouseMove={(e) => {
                  if (latencies) handlePointerMove(seg.id, e);
                }}
                onMouseLeave={handleLeave}
                className={`rounded-lg px-1.5 py-1 transition-colors duration-150 ${
                  isHovered
                    ? 'bg-[#F4F2ED] dark:bg-white/[0.06]'
                    : 'hover:bg-[#FAF9F6] dark:hover:bg-white/[0.03]'
                }`}
              >
                <div className="mb-1 flex items-center justify-between gap-1.5 font-mono text-[10.5px] tabular-nums">
                  <span className="flex min-w-0 items-center gap-1.5 text-[#1C1917] dark:text-zinc-200">
                    <span
                      className="h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: seg.stroke }}
                      aria-hidden="true"
                    />
                    <span className="whitespace-nowrap font-sans text-[11px] font-medium">
                      {seg.label}
                    </span>
                  </span>
                  <span className="flex shrink-0 items-center gap-1.5">
                    <span className="text-[10px] text-[#57534E] dark:text-zinc-400">
                      {latencies && sumMeasuredMs > 0 ? `${Math.round(seg.pct)}%` : '—'}
                    </span>
                    <span className="min-w-[38px] text-right font-semibold text-[#1C1917] dark:text-zinc-100">
                      {latencies ? formatLatencyMs(seg.ms) : '—'}
                    </span>
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#F4F2ED] dark:bg-white/[0.07]">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${barWidth}%`,
                      backgroundColor: seg.stroke,
                      opacity: hoveredId && !isHovered ? 0.35 : 1,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Viewport-Clamped Floating Hover Tooltip */}
      {activeSegment && latencies && tooltipPos && (
        <div
          role="tooltip"
          style={{ left: tooltipPos.left, top: tooltipPos.top }}
          className="pointer-events-none fixed z-50 w-[196px] rounded-xl border border-[#E7E5E4] bg-white px-3 py-2.5 shadow-[0_8px_24px_rgba(28,25,23,0.12)] dark:border-white/[0.12] dark:bg-[#18181F]"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-xs font-semibold text-[#1C1917] dark:text-zinc-100">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: activeSegment.stroke }}
                aria-hidden="true"
              />
              {activeSegment.label}
            </span>
            <span className="font-mono text-[11px] font-semibold tabular-nums text-[#57534E] dark:text-zinc-400">
              {activeSegment.pct.toFixed(1)}%
            </span>
          </div>
          <div className="mt-1.5 flex items-baseline justify-between font-mono text-[11px] tabular-nums">
            <span className="text-[#57534E] dark:text-zinc-400">Duration</span>
            <span className="font-semibold text-[#1C1917] dark:text-zinc-100">
              {formatLatencyMs(activeSegment.ms)}
            </span>
          </div>
          <div className="mt-0.5 flex items-baseline justify-between font-mono text-[10px] tabular-nums text-[#78716C] dark:text-zinc-500">
            <span>Total trace</span>
            <span>{formatLatencyMs(latencies.totalMs)}</span>
          </div>
        </div>
      )}
    </div>
  );
}
