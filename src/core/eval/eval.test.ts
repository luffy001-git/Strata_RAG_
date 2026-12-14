import assert from 'node:assert/strict';
import test from 'node:test';
import type { EvalResult, EvalRun } from '../../domain/schemas';
import { DEFAULT_STRATEGY_CONFIG } from '../../domain/schemas';
import {
  generateReadmeBenchmarkMarkdown,
  parseEvalJsonl,
  serializeEvalJsonl,
} from './jsonl';
import {
  computePercentile,
  computeRetrievalHitAndMrr,
  findDocumentsNeedingReindex,
  summarizeEvalResults,
} from './metrics';

test('retrieval hit rate and MRR match exact snippet and rank position', () => {
  const chunks = [
    { pageNumber: 1, content: 'Overview of cluster deployment.' },
    { pageNumber: 2, content: 'When a range exceeds 640 MB, the leaseholder proposes an atomic SplitTrigger command.' },
  ];

  const hit = computeRetrievalHitAndMrr(chunks, {
    ground_truth_snippet: 'range exceeds 640 MB, the leaseholder proposes an atomic SplitTrigger',
    expected_page: 2,
    is_unanswerable: false,
  });

  assert.equal(hit.hitAtK, true);
  assert.equal(hit.reciprocalRank, 0.5);

  const miss = computeRetrievalHitAndMrr(chunks, {
    ground_truth_snippet: 'AES-256-GCM encryption keys wrapped by KMS',
    expected_page: 3,
    is_unanswerable: false,
  });

  assert.equal(miss.hitAtK, false);
  assert.equal(miss.reciprocalRank, 0);
});

test('percentiles and eval summary aggregate KPIs accurately', () => {
  assert.equal(computePercentile([100, 200, 300, 400, 1000], 50), 300);
  assert.equal(computePercentile([100, 200, 300, 400, 1000], 95), 880);

  const mockResults: EvalResult[] = [
    {
      id: 'r1',
      runId: 'run1',
      caseId: 'c1',
      question: 'Q1',
      expectedAnswer: 'A1',
      groundTruthSnippet: 'S1',
      expectedPage: 1,
      isUnanswerable: false,
      actualAnswer: 'Answer [1]',
      abstained: false,
      hitAtK: true,
      reciprocalRank: 1.0,
      groundednessScore: 0.95,
      citationAccuracyScore: 1.0,
      hasHallucinatedCitation: false,
      abstentionCorrect: true,
      judgeRationale: 'Supported',
      topScore: 0.91,
      latencyMs: 220,
      totalTokens: 500,
      estimatedCostUsd: 0.00012,
      retrievedChunkIds: ['chk1'],
      retrievedPages: [1],
      error: null,
    },
    {
      id: 'r2',
      runId: 'run1',
      caseId: 'c2',
      question: 'Q2',
      expectedAnswer: 'A2',
      groundTruthSnippet: 'S2',
      expectedPage: 2,
      isUnanswerable: false,
      actualAnswer: 'Answer [2]',
      abstained: false,
      hitAtK: false,
      reciprocalRank: 0,
      groundednessScore: 0.4,
      citationAccuracyScore: 0.2,
      hasHallucinatedCitation: true,
      abstentionCorrect: true,
      judgeRationale: 'Hallucinated citation',
      topScore: 0.55,
      latencyMs: 600,
      totalTokens: 700,
      estimatedCostUsd: 0.00018,
      retrievedChunkIds: ['chk2'],
      retrievedPages: [1],
      error: null,
    },
    {
      id: 'r3',
      runId: 'run1',
      caseId: 'c3',
      question: 'Unanswerable Q3',
      expectedAnswer: 'None',
      groundTruthSnippet: '',
      expectedPage: null,
      isUnanswerable: true,
      actualAnswer: 'Insufficient evidence in indexed documents to answer this reliably.',
      abstained: true,
      hitAtK: false,
      reciprocalRank: 0,
      groundednessScore: 1.0,
      citationAccuracyScore: 1.0,
      hasHallucinatedCitation: false,
      abstentionCorrect: true,
      judgeRationale: 'Abstained correctly',
      topScore: 0.12,
      latencyMs: 140,
      totalTokens: 200,
      estimatedCostUsd: 0.00004,
      retrievedChunkIds: ['chk1'],
      retrievedPages: [1],
      error: null,
    },
  ];

  const summary = summarizeEvalResults(mockResults, 3);
  assert.equal(summary.hitRateAtK, 0.5);
  assert.equal(summary.mrr, 0.5);
  assert.equal(summary.abstentionAccuracy, 1.0);
  assert.equal(summary.retrievalMissCount, 1);
  assert.equal(summary.hallucinatedCitationCount, 1);
  assert.equal(summary.totalTokens, 1400);
});

test('JSONL round-trip serialization and README markdown export format cleanly', () => {
  const raw = [
    JSON.stringify({
      id: 'q1',
      question: 'What is the WAL file size?',
      expected_answer: '64 MB',
      ground_truth_snippet: 'segmented into 64 MB files',
      expected_page: 2,
      is_unanswerable: false,
    }),
    'not valid json',
  ].join('\n');

  const parsed = parseEvalJsonl(raw);
  assert.equal(parsed.cases.length, 1);
  assert.equal(parsed.errors.length, 1);
  assert.equal(parsed.errors[0].line, 2);

  const serialized = serializeEvalJsonl(parsed.cases);
  assert.equal(parseEvalJsonl(serialized).cases.length, 1);

  const mockRun: EvalRun = {
    id: 'eval_1',
    name: 'Run B: Semantic + Hybrid RRF',
    datasetId: 'ds_1',
    datasetName: 'Helios Benchmark',
    documentIds: ['doc_1'],
    strategy: DEFAULT_STRATEGY_CONFIG,
    status: 'completed',
    summary: summarizeEvalResults([], 0),
    startedAt: '2026-01-01T00:00:00Z',
    completedAt: '2026-01-01T00:01:00Z',
  };

  const md = generateReadmeBenchmarkMarkdown([mockRun], 'Local IndexedDB');
  assert.ok(md.includes('## RAG Evaluation Benchmark Report'));
  assert.ok(md.includes('Run B: Semantic + Hybrid RRF'));
  assert.ok(md.includes('Local IndexedDB'));
});

test('findDocumentsNeedingReindex detects strategy and chunk dimension mismatches', () => {
  const docs = [
    {
      id: 'd1',
      title: 'Matched Semantic',
      chunkingStrategy: 'semantic' as const,
      chunkSize: 600,
      chunkOverlap: 100,
      rawPages: [{ pageNumber: 1, text: 'hello', headings: [] }],
    },
    {
      id: 'd2',
      title: 'Mismatched Strategy',
      chunkingStrategy: 'fixed' as const,
      chunkSize: 512,
      chunkOverlap: 64,
      rawPages: [{ pageNumber: 1, text: 'world', headings: [] }],
    },
    {
      id: 'd3',
      title: 'Mismatched Size',
      chunkingStrategy: 'semantic' as const,
      chunkSize: 400,
      chunkOverlap: 100,
      rawPages: [{ pageNumber: 1, text: 'size diff', headings: [] }],
    },
    {
      id: 'd4',
      title: 'No Raw Pages',
      chunkingStrategy: 'fixed' as const,
      chunkSize: 512,
      chunkOverlap: 64,
      rawPages: [],
    },
  ];

  const strictMismatches = findDocumentsNeedingReindex(
    docs,
    { chunkingStrategy: 'semantic', chunkSize: 600, chunkOverlap: 100 },
    { matchSizeAndOverlap: true }
  );
  assert.deepEqual(
    strictMismatches.map((d) => d.id),
    ['d2', 'd3']
  );

  const strategyOnlyMismatches = findDocumentsNeedingReindex(
    docs,
    { chunkingStrategy: 'semantic', chunkSize: 600, chunkOverlap: 100 },
    { matchSizeAndOverlap: false }
  );
  assert.deepEqual(
    strategyOnlyMismatches.map((d) => d.id),
    ['d2']
  );
});
