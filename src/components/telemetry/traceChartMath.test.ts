import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildLatencyDonutSegments,
  buildMultiSignalRows,
  clampTooltipPosition,
} from './traceChartMath';
import type { RetrievedChunk, StageLatencies } from '../../domain/schemas';

test('buildLatencyDonutSegments computes 5 pastel stages summing to 100% and full circumference', () => {
  const latencies: StageLatencies = {
    embedMs: 200,
    retrieveMs: 100,
    rerankMs: 300,
    ttftMs: 200,
    generateMs: 400, // streamMs = 400 - 200 = 200
    totalMs: 1000,
  };
  const circ = 2 * Math.PI * 48;
  const { segments, sumMeasuredMs } = buildLatencyDonutSegments(latencies, circ);

  assert.equal(segments.length, 5);
  assert.equal(sumMeasuredMs, 1000);
  const totalPct = segments.reduce((acc, s) => acc + s.pct, 0);
  const totalDash = segments.reduce((acc, s) => acc + s.dashLength, 0);
  assert.ok(Math.abs(totalPct - 100) < 1e-6);
  assert.ok(Math.abs(totalDash - circ) < 1e-6);
  assert.equal(segments.find((s) => s.id === 'stream')?.ms, 200);
});

test('buildLatencyDonutSegments handles null latencies without NaN', () => {
  const { segments, sumMeasuredMs } = buildLatencyDonutSegments(null, 300);
  assert.equal(sumMeasuredMs, 0);
  for (const seg of segments) {
    assert.equal(seg.ms, 0);
    assert.equal(seg.pct, 0);
    assert.equal(Number.isNaN(seg.dashLength), false);
  }
});

test('buildMultiSignalRows normalizes BM25 and RRF dynamically while preserving raw 3-decimal scores', () => {
  const chunks: RetrievedChunk[] = [
    {
      chunkId: 'c1',
      documentId: 'd1',
      documentTitle: 'Spec',
      chunkIndex: 0,
      citationIndex: 1,
      pageNumber: 2,
      sectionHeader: 'Overview',
      content: 'Sample passage',
      tokenCount: 40,
      cosineScore: 0.812,
      bm25Score: 8.4,
      rrfScore: 0.0325,
      rerankScore: 0.91,
      rerankRationale: 'Direct match',
      denseRank: 1,
      sparseRank: 1,
      effectiveScore: 0.91,
    },
    {
      chunkId: 'c2',
      documentId: 'd1',
      documentTitle: 'Spec',
      chunkIndex: 1,
      citationIndex: 2,
      pageNumber: 5,
      sectionHeader: 'Details',
      content: 'Secondary passage',
      tokenCount: 35,
      cosineScore: 0.5,
      bm25Score: 4.2,
      rrfScore: 0.01625,
      rerankScore: null,
      rerankRationale: null,
      denseRank: 2,
      sparseRank: 2,
      effectiveScore: 0.5,
    },
  ];

  const rows = buildMultiSignalRows(chunks);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].bm25Norm, 1);
  assert.equal(rows[1].bm25Norm, 0.5);
  assert.equal(rows[0].cosineRaw, 0.812);
  assert.equal(rows[1].rerankNorm, 0);
});

test('clampTooltipPosition flips left near right viewport edge and clamps vertically', () => {
  const flipped = clampTooltipPosition(1380, 30, 228, 138, 1440, 900);
  assert.equal(flipped.placement, 'left');
  assert.ok(flipped.left >= 12 && flipped.left + 228 <= 1428);
  assert.ok(flipped.top >= 12);

  const normal = clampTooltipPosition(200, 450, 228, 138, 1440, 900);
  assert.equal(normal.placement, 'right');
  assert.equal(normal.left, 214);
});
