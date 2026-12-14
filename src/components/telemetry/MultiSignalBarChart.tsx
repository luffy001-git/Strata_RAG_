import React, { useMemo, useState } from 'react';
import type { RetrievedChunk } from '../../domain/schemas';
import {
  buildMultiSignalRows,
  clampTooltipPosition,
  type MultiSignalChunkRow,
} from './traceChartMath';

interface MultiSignalBarChartProps {
  chunks: RetrievedChunk[];
  activeCitationIndex: number | null;
  onChunkHover?: (citationIndex: number | null) => void;
  onChunkClick?: (citationIndex: number) => void;
}

const SIGNALS = [
  { key: 'cosine', label: 'Cosine', color: '#6366F1' },
  { key: 'bm25', label: 'BM25', color: '#0EA5E9' },
  { key: 'rrf', label: 'RRF', color: '#10B981' },
  { key: 'rerank', label: 'Rerank', color: '#F97316' },
] as const;

const CHART_WIDTH = 332;
const LABEL_COL_W = 40;
const RIGHT_PAD = 12;
const PLOT_W = CHART_WIDTH - LABEL_COL_W - RIGHT_PAD;
const TOP_PAD = 8;
const BOTTOM_AXIS_H = 20;
const BAR_H = 5.5;
const BAR_GAP = 2.5;
const GROUP_INNER_H = SIGNALS.length * BAR_H + (SIGNALS.length - 1) * BAR_GAP;
const GROUP_GAP = 14;
const ROW_STEP = GROUP_INNER_H + GROUP_GAP;

export function MultiSignalBarChart({
  chunks,
  activeCitationIndex,
  onChunkHover,
  onChunkClick,
}: MultiSignalBarChartProps) {
  const rows = useMemo(() => buildMultiSignalRows(chunks), [chunks]);
  const [hoveredRow, setHoveredRow] = useState<MultiSignalChunkRow | null>(null);
  const [tooltipPos, setTooltipPos] = useState<{ left: number; top: number } | null>(null);

  if (rows.length === 0) {
    return (
      <div className="studio-well rounded-xl p-4 text-xs leading-relaxed text-[#57534E] dark:text-zinc-400">
        Run a query to compare normalized Cosine, BM25, RRF, and Rerank signals across each retrieved chunk.
      </div>
    );
  }

  const svgHeight = TOP_PAD + rows.length * ROW_STEP - GROUP_GAP + 10 + BOTTOM_AXIS_H;
  const plotBottom = svgHeight - BOTTOM_AXIS_H;

  const handleRowPointer = (row: MultiSignalChunkRow, e: React.MouseEvent) => {
    setHoveredRow(row);
    onChunkHover?.(row.citationIndex);
    const coords = clampTooltipPosition(
      e.clientX,
      e.clientY,
      228,
      138,
      window.innerWidth,
      window.innerHeight
    );
    setTooltipPos({ left: coords.left, top: coords.top });
  };

  const handleRowLeave = () => {
    setHoveredRow(null);
    setTooltipPos(null);
    onChunkHover?.(null);
  };

  return (
    <div className="studio-card rounded-xl p-3.5">
      {/* Legend strip */}
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 border-b border-[#E7E5E4] pb-2 dark:border-white/[0.08]">
        <div className="flex flex-wrap items-center gap-3">
          {SIGNALS.map((sig) => (
            <span
              key={sig.key}
              className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#57534E] dark:text-zinc-300"
            >
              <span
                className="h-2 w-2 rounded-[3px]"
                style={{ backgroundColor: sig.color }}
                aria-hidden="true"
              />
              {sig.label}
            </span>
          ))}
        </div>
        <span className="font-mono text-[10px] tabular-nums text-[#78716C] dark:text-zinc-500">
          norm 0–1
        </span>
      </div>

      {/* Responsive Grouped Horizontal SVG Bar Chart */}
      <svg
        viewBox={`0 0 ${CHART_WIDTH} ${svgHeight}`}
        className="h-auto w-full select-none"
        role="img"
        aria-label={`Multi-signal retrieval scores across ${rows.length} retrieved chunks`}
      >
        {/* Subtle vertical reference gridlines */}
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const x = LABEL_COL_W + tick * PLOT_W;
          return (
            <g key={tick}>
              <line
                x1={x}
                y1={TOP_PAD - 2}
                x2={x}
                y2={plotBottom}
                stroke="currentColor"
                strokeDasharray={tick === 0 ? undefined : '2 3'}
                className="text-[#E7E5E4] dark:text-white/[0.08]"
              />
              {(tick === 0 || tick === 0.5 || tick === 1) && (
                <text
                  x={x}
                  y={svgHeight - 4}
                  textAnchor={tick === 0 ? 'start' : tick === 1 ? 'end' : 'middle'}
                  className="fill-[#78716C] font-mono text-[9px] tabular-nums dark:fill-zinc-500"
                >
                  {tick.toFixed(1)}
                </text>
              )}
            </g>
          );
        })}

        {/* Chunk groups (#1 .. #K) */}
        {rows.map((row, rowIdx) => {
          const groupY = TOP_PAD + rowIdx * ROW_STEP;
          const isHighlighted =
            activeCitationIndex === row.citationIndex ||
            hoveredRow?.citationIndex === row.citationIndex;

          const barValues = [
            { color: '#6366F1', norm: row.cosineNorm, present: row.cosineRaw !== null },
            { color: '#0EA5E9', norm: row.bm25Norm, present: row.bm25Raw !== null },
            { color: '#10B981', norm: row.rrfNorm, present: row.rrfRaw !== null },
            { color: '#F97316', norm: row.rerankNorm, present: row.rerankRaw !== null },
          ];

          return (
            <g
              key={row.chunkId}
              className="cursor-pointer"
              onMouseMove={(e) => handleRowPointer(row, e)}
              onMouseLeave={handleRowLeave}
              onClick={() => onChunkClick?.(row.citationIndex)}
            >
              {/* Row hover backdrop */}
              <rect
                x={2}
                y={groupY - 4}
                width={CHART_WIDTH - 4}
                height={GROUP_INNER_H + 8}
                rx={6}
                className={`transition-colors duration-150 ${
                  isHighlighted
                    ? 'fill-[#EEF2FF] dark:fill-indigo-500/15'
                    : 'fill-transparent'
                }`}
              />

              {/* Chunk Rank Label (#1 .. #K) */}
              <text
                x={8}
                y={groupY + GROUP_INNER_H / 2 + 1}
                dominantBaseline="middle"
                className={`font-mono text-[10px] font-semibold tabular-nums ${
                  isHighlighted
                    ? 'fill-[#4338CA] dark:fill-indigo-300'
                    : 'fill-[#57534E] dark:fill-zinc-400'
                }`}
              >
                #{row.citationIndex}
              </text>

              {/* 4 grouped horizontal signal bars */}
              {barValues.map((bar, bIdx) => {
                const y = groupY + bIdx * (BAR_H + BAR_GAP);
                const width = bar.present ? Math.max(3, bar.norm * PLOT_W) : 0;

                return (
                  <g key={bIdx}>
                    <rect
                      x={LABEL_COL_W}
                      y={y}
                      width={PLOT_W}
                      height={BAR_H}
                      rx={2.5}
                      className="fill-[#F4F2ED] dark:fill-white/[0.06]"
                    />
                    {width > 0 && (
                      <rect
                        x={LABEL_COL_W}
                        y={y}
                        width={width}
                        height={BAR_H}
                        rx={2.5}
                        fill={bar.color}
                        style={{
                          opacity:
                            hoveredRow && hoveredRow.citationIndex !== row.citationIndex
                              ? 0.45
                              : 1,
                        }}
                      />
                    )}
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>

      {/* Viewport-Clamped Floating Hover Tooltip */}
      {hoveredRow && tooltipPos && (
        <div
          role="tooltip"
          style={{ left: tooltipPos.left, top: tooltipPos.top }}
          className="pointer-events-none fixed z-50 w-[228px] rounded-xl border border-[#E7E5E4] bg-white p-3 shadow-[0_10px_28px_rgba(28,25,23,0.14)] dark:border-white/[0.12] dark:bg-[#18181F]"
        >
          <div className="flex items-center justify-between gap-2 border-b border-[#E7E5E4] pb-1.5 dark:border-white/[0.08]">
            <span className="truncate font-mono text-[11px] font-semibold text-[#1C1917] dark:text-zinc-100">
              Chunk #{hoveredRow.citationIndex} · p.{hoveredRow.pageNumber}
            </span>
            <span className="shrink-0 rounded-md border border-[#FED7AA] bg-[#FFF7ED] px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-[#C2410C]">
              {hoveredRow.effectiveScore.toFixed(3)}
            </span>
          </div>

          <div className="mt-2 space-y-1 font-mono text-[11px] tabular-nums">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[#57534E] dark:text-zinc-400">
                <span className="h-2 w-2 rounded-full bg-[#6366F1]" aria-hidden="true" />
                Cosine
              </span>
              <span className="font-semibold text-[#1C1917] dark:text-zinc-100">
                {hoveredRow.cosineRaw !== null ? hoveredRow.cosineRaw.toFixed(3) : '—'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[#57534E] dark:text-zinc-400">
                <span className="h-2 w-2 rounded-full bg-[#0EA5E9]" aria-hidden="true" />
                BM25
              </span>
              <span className="font-semibold text-[#1C1917] dark:text-zinc-100">
                {hoveredRow.bm25Raw !== null ? hoveredRow.bm25Raw.toFixed(3) : '—'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[#57534E] dark:text-zinc-400">
                <span className="h-2 w-2 rounded-full bg-[#10B981]" aria-hidden="true" />
                RRF
              </span>
              <span className="font-semibold text-[#1C1917] dark:text-zinc-100">
                {hoveredRow.rrfRaw !== null ? hoveredRow.rrfRaw.toFixed(3) : '—'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[#57534E] dark:text-zinc-400">
                <span className="h-2 w-2 rounded-full bg-[#F97316]" aria-hidden="true" />
                Rerank
              </span>
              <span className="font-semibold text-[#1C1917] dark:text-zinc-100">
                {hoveredRow.rerankRaw !== null ? hoveredRow.rerankRaw.toFixed(3) : '—'}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
