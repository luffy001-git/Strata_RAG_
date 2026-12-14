import React from 'react';
import type { RetrievedChunk } from '../../domain/schemas';

interface ScoreBreakdownMetersProps {
  chunk: RetrievedChunk;
  abstentionThreshold: number;
}

const SEGMENTS = 5;

function SegmentedMeter({
  label,
  valueText,
  normalized,
  activeColor,
}: {
  label: string;
  valueText: string;
  normalized: number | null;
  activeColor: string;
}) {
  const filled = normalized === null ? 0 : Math.round(Math.max(0, Math.min(1, normalized)) * SEGMENTS);

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-1 font-mono text-[10px] tabular-nums">
        <span className="text-zinc-500 dark:text-zinc-400">{label}</span>
        <span className="font-medium text-zinc-800 dark:text-zinc-200">{valueText}</span>
      </div>
      <div className="grid grid-cols-5 gap-0.5" aria-hidden="true">
        {Array.from({ length: SEGMENTS }).map((_, idx) => (
          <span
            key={idx}
            className={`h-1 rounded-[2px] transition-colors ${
              normalized !== null && idx < filled
                ? activeColor
                : 'bg-zinc-200 dark:bg-white/[0.08]'
            }`}
          />
        ))}
      </div>
    </div>
  );
}

export function RelevancePill({
  score,
  threshold,
}: {
  score: number;
  threshold: number;
}) {
  const high = score >= Math.max(0.7, threshold + 0.15);
  const passing = score >= threshold;

  const tone = high
    ? 'border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300'
    : passing
      ? 'border-amber-500/35 bg-amber-500/12 text-amber-700 dark:text-amber-300'
      : 'border-rose-500/35 bg-rose-500/12 text-rose-700 dark:text-rose-300';

  const label = high ? 'High' : passing ? 'Pass' : 'Low';

  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums ${tone}`}
    >
      <span>{label}</span>
      <span className="opacity-80">{score.toFixed(2)}</span>
    </span>
  );
}

export function ScoreBreakdownMeters({
  chunk,
  abstentionThreshold,
}: ScoreBreakdownMetersProps) {
  // Normalize BM25 roughly to [0..1] (typical top BM25 scores span 0..12) and RRF (k=60 max ~0.033)
  const normCosine = chunk.cosineScore !== null ? Math.max(0, Math.min(1, chunk.cosineScore)) : null;
  const normBm25 = chunk.bm25Score !== null ? Math.max(0, Math.min(1, chunk.bm25Score / 10)) : null;
  const normRrf = chunk.rrfScore !== null ? Math.max(0, Math.min(1, chunk.rrfScore / 0.032)) : null;
  const normRerank = chunk.rerankScore !== null ? Math.max(0, Math.min(1, chunk.rerankScore)) : null;

  const rerankColor =
    chunk.rerankScore !== null && chunk.rerankScore >= abstentionThreshold
      ? 'bg-emerald-500'
      : 'bg-rose-500';

  return (
    <div className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-2 rounded-lg border border-[#E6E4DD] bg-[#F7F6F2]/80 p-2.5 dark:border-white/[0.06] dark:bg-black/30">
      <SegmentedMeter
        label="Cosine"
        valueText={chunk.cosineScore !== null ? chunk.cosineScore.toFixed(3) : '—'}
        normalized={normCosine}
        activeColor="bg-amber-500"
      />
      <SegmentedMeter
        label="BM25"
        valueText={chunk.bm25Score !== null ? chunk.bm25Score.toFixed(2) : '—'}
        normalized={normBm25}
        activeColor="bg-sky-400"
      />
      <SegmentedMeter
        label="RRF"
        valueText={chunk.rrfScore !== null ? chunk.rrfScore.toFixed(4) : '—'}
        normalized={normRrf}
        activeColor="bg-amber-400"
      />
      <SegmentedMeter
        label="Rerank"
        valueText={chunk.rerankScore !== null ? chunk.rerankScore.toFixed(3) : '—'}
        normalized={normRerank}
        activeColor={rerankColor}
      />
    </div>
  );
}
