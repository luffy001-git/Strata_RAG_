import type { RetrievedChunk, StageLatencies } from '../../domain/schemas';

export type LatencyStageId = 'embed' | 'retrieve' | 'rerank' | 'ttft' | 'stream';

export interface LatencyDonutSegment {
  id: LatencyStageId;
  label: string;
  shortLabel: string;
  ms: number;
  pct: number;
  stroke: string;
  fillSoft: string;
  borderSoft: string;
  textInk: string;
  dashLength: number;
  dashOffset: number;
}

export interface MultiSignalChunkRow {
  citationIndex: number;
  chunkId: string;
  pageNumber: number;
  sectionHeader: string;
  effectiveScore: number;
  cosineRaw: number | null;
  bm25Raw: number | null;
  rrfRaw: number | null;
  rerankRaw: number | null;
  cosineNorm: number;
  bm25Norm: number;
  rrfNorm: number;
  rerankNorm: number;
}

export interface ClampedTooltipCoords {
  left: number;
  top: number;
  placement: 'left' | 'right';
}

export function formatLatencyMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0ms';
  if (ms < 10) return `${ms.toFixed(1)}ms`;
  return `${Math.round(ms)}ms`;
}

/**
 * Breaks live StageLatencies into 5 coordinated pastel stages
 * (Embed, Hybrid Retrieve, Rerank, TTFT, Stream) and computes SVG donut geometry.
 */
export function buildLatencyDonutSegments(
  latencies: StageLatencies | null,
  circumference: number
): { segments: LatencyDonutSegment[]; sumMeasuredMs: number } {
  const streamMs = latencies ? Math.max(0, latencies.generateMs - latencies.ttftMs) : 0;

  const rawStages: Array<{
    id: LatencyStageId;
    label: string;
    shortLabel: string;
    ms: number;
    stroke: string;
    fillSoft: string;
    borderSoft: string;
    textInk: string;
  }> = [
    {
      id: 'embed',
      label: 'Embed',
      shortLabel: 'Embed',
      ms: latencies ? Math.max(0, latencies.embedMs) : 0,
      stroke: '#6366F1',
      fillSoft: '#EEF2FF',
      borderSoft: '#C7D2FE',
      textInk: '#4338CA',
    },
    {
      id: 'retrieve',
      label: 'Hybrid Retrieve',
      shortLabel: 'Retrieve',
      ms: latencies ? Math.max(0, latencies.retrieveMs) : 0,
      stroke: '#0EA5E9',
      fillSoft: '#F0F9FF',
      borderSoft: '#BAE6FD',
      textInk: '#0369A1',
    },
    {
      id: 'rerank',
      label: 'Rerank',
      shortLabel: 'Rerank',
      ms: latencies ? Math.max(0, latencies.rerankMs) : 0,
      stroke: '#F97316',
      fillSoft: '#FFF7ED',
      borderSoft: '#FED7AA',
      textInk: '#C2410C',
    },
    {
      id: 'ttft',
      label: 'TTFT',
      shortLabel: 'TTFT',
      ms: latencies ? Math.max(0, latencies.ttftMs) : 0,
      stroke: '#10B981',
      fillSoft: '#ECFDF5',
      borderSoft: '#A7F3D0',
      textInk: '#047857',
    },
    {
      id: 'stream',
      label: 'Stream',
      shortLabel: 'Stream',
      ms: streamMs,
      stroke: '#8B5CF6',
      fillSoft: '#F5F3FF',
      borderSoft: '#DDD6FE',
      textInk: '#6D28D9',
    },
  ];

  const sumMeasuredMs = rawStages.reduce((acc, stage) => acc + stage.ms, 0);
  let cumulativeArc = 0;

  const segments: LatencyDonutSegment[] = rawStages.map((stage) => {
    const ratio = sumMeasuredMs > 0 ? stage.ms / sumMeasuredMs : 0;
    const pct = ratio * 100;
    const dashLength = ratio * circumference;
    const dashOffset = -cumulativeArc;
    cumulativeArc += dashLength;

    return {
      ...stage,
      pct,
      dashLength,
      dashOffset,
    };
  });

  return { segments, sumMeasuredMs };
}

/**
 * Normalizes Cosine, BM25, RRF, and Rerank scores onto [0..1] for grouped horizontal SVG bars
 * while preserving exact raw values for 3-decimal hover tooltips.
 */
export function buildMultiSignalRows(chunks: RetrievedChunk[]): MultiSignalChunkRow[] {
  if (chunks.length === 0) return [];

  let maxBm25 = 0;
  let maxRrf = 0;
  for (const chunk of chunks) {
    if (chunk.bm25Score !== null && chunk.bm25Score > maxBm25) {
      maxBm25 = chunk.bm25Score;
    }
    if (chunk.rrfScore !== null && chunk.rrfScore > maxRrf) {
      maxRrf = chunk.rrfScore;
    }
  }

  const bm25Denom = maxBm25 > 0 ? maxBm25 : 1;
  const rrfDenom = Math.max(maxRrf, 0.032);

  return chunks.map((chunk) => ({
    citationIndex: chunk.citationIndex,
    chunkId: chunk.chunkId,
    pageNumber: chunk.pageNumber,
    sectionHeader: chunk.sectionHeader,
    effectiveScore: chunk.effectiveScore,
    cosineRaw: chunk.cosineScore,
    bm25Raw: chunk.bm25Score,
    rrfRaw: chunk.rrfScore,
    rerankRaw: chunk.rerankScore,
    cosineNorm: chunk.cosineScore !== null ? Math.max(0, Math.min(1, chunk.cosineScore)) : 0,
    bm25Norm: chunk.bm25Score !== null ? Math.max(0, Math.min(1, chunk.bm25Score / bm25Denom)) : 0,
    rrfNorm: chunk.rrfScore !== null ? Math.max(0, Math.min(1, chunk.rrfScore / rrfDenom)) : 0,
    rerankNorm: chunk.rerankScore !== null ? Math.max(0, Math.min(1, chunk.rerankScore)) : 0,
  }));
}

/**
 * Computes fixed viewport-clamped tooltip coordinates, flipping left near the right edge
 * (e.g. inside the 380px Right Trace Inspector) and clamping vertically so tooltips never clip.
 */
export function clampTooltipPosition(
  pointerX: number,
  pointerY: number,
  tooltipWidth: number,
  tooltipHeight: number,
  viewportWidth: number,
  viewportHeight: number,
  margin = 12
): ClampedTooltipCoords {
  const offset = 14;
  const fitsRight = pointerX + offset + tooltipWidth + margin <= viewportWidth;
  const placement: 'left' | 'right' = fitsRight ? 'right' : 'left';

  let left = fitsRight ? pointerX + offset : pointerX - tooltipWidth - offset;
  left = Math.max(margin, Math.min(viewportWidth - tooltipWidth - margin, left));

  let top = pointerY - tooltipHeight / 2;
  top = Math.max(margin, Math.min(viewportHeight - tooltipHeight - margin, top));

  return { left, top, placement };
}
