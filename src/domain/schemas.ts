import { z } from 'zod';

export const ChunkingStrategySchema = z.enum(['fixed', 'semantic']);
export type ChunkingStrategy = z.infer<typeof ChunkingStrategySchema>;

export const RetrievalModeSchema = z.enum(['dense', 'bm25', 'hybrid']);
export type RetrievalMode = z.infer<typeof RetrievalModeSchema>;

export const StrategyConfigSchema = z.object({
  id: z.string().min(1).optional(),
  label: z.string().min(1).default('Hybrid RRF + Rerank'),
  chunkingStrategy: ChunkingStrategySchema.default('semantic'),
  chunkSize: z.number().int().min(128).max(4096).default(600),
  chunkOverlap: z.number().int().min(0).max(1024).default(100),
  semanticDropThreshold: z.number().min(0.1).max(0.95).default(0.72),
  retrievalMode: RetrievalModeSchema.default('hybrid'),
  topK: z.number().int().min(1).max(20).default(5),
  rrfK: z.number().int().min(1).max(200).default(60),
  useReranker: z.boolean().default(true),
  abstentionThreshold: z.number().min(0).max(1).default(0.45),
});
export type StrategyConfig = z.infer<typeof StrategyConfigSchema>;

export const DEFAULT_STRATEGY_CONFIG: StrategyConfig = {
  label: 'Semantic + Hybrid RRF + Rerank',
  chunkingStrategy: 'semantic',
  chunkSize: 600,
  chunkOverlap: 100,
  semanticDropThreshold: 0.72,
  retrievalMode: 'hybrid',
  topK: 5,
  rrfK: 60,
  useReranker: true,
  abstentionThreshold: 0.45,
};

export const ParsedPageSchema = z.object({
  pageNumber: z.number().int().min(1),
  text: z.string(),
  headings: z.array(z.string()),
});
export type ParsedPage = z.infer<typeof ParsedPageSchema>;

export const DocumentSourceTypeSchema = z.enum(['pdf', 'markdown', 'text']);
export type DocumentSourceType = z.infer<typeof DocumentSourceTypeSchema>;

export const DocumentSchema = z.object({
  id: z.string().min(1),
  title: z.string().min(1),
  fileName: z.string().min(1),
  sourceType: DocumentSourceTypeSchema,
  contentHash: z.string().min(16),
  byteSize: z.number().int().nonnegative(),
  pageCount: z.number().int().min(1),
  chunkCount: z.number().int().nonnegative(),
  totalTokens: z.number().int().nonnegative(),
  chunkingStrategy: ChunkingStrategySchema,
  chunkSize: z.number().int().min(128),
  chunkOverlap: z.number().int().nonnegative(),
  rawPages: z.array(ParsedPageSchema),
  createdAt: z.string(),
  updatedAt: z.string(),
});
export type Document = z.infer<typeof DocumentSchema>;

export const ChunkSchema = z.object({
  id: z.string().min(1),
  documentId: z.string().min(1),
  chunkIndex: z.number().int().nonnegative(),
  pageNumber: z.number().int().min(1),
  sectionHeader: z.string(),
  content: z.string(),
  tokenCount: z.number().int().nonnegative(),
  charStart: z.number().int().nonnegative(),
  charEnd: z.number().int().nonnegative(),
  overlapStart: z.number().int().nonnegative(),
  overlapEnd: z.number().int().nonnegative(),
  strategy: ChunkingStrategySchema,
  embedding: z.array(z.number()),
  createdAt: z.string(),
});
export type Chunk = z.infer<typeof ChunkSchema>;

export const RetrievedChunkSchema = z.object({
  chunkId: z.string().min(1),
  documentId: z.string().min(1),
  documentTitle: z.string(),
  chunkIndex: z.number().int().nonnegative(),
  citationIndex: z.number().int().min(1),
  pageNumber: z.number().int().min(1),
  sectionHeader: z.string(),
  content: z.string(),
  tokenCount: z.number().int().nonnegative(),
  cosineScore: z.number().nullable(),
  bm25Score: z.number().nullable(),
  rrfScore: z.number().nullable(),
  rerankScore: z.number().nullable(),
  rerankRationale: z.string().nullable(),
  denseRank: z.number().int().nullable(),
  sparseRank: z.number().int().nullable(),
  effectiveScore: z.number(),
});
export type RetrievedChunk = z.infer<typeof RetrievedChunkSchema>;

export const StageLatenciesSchema = z.object({
  embedMs: z.number().nonnegative(),
  retrieveMs: z.number().nonnegative(),
  rerankMs: z.number().nonnegative(),
  ttftMs: z.number().nonnegative(),
  generateMs: z.number().nonnegative(),
  totalMs: z.number().nonnegative(),
});
export type StageLatencies = z.infer<typeof StageLatenciesSchema>;

export const TokenUsageSchema = z.object({
  embeddingTokens: z.number().int().nonnegative(),
  promptTokens: z.number().int().nonnegative(),
  completionTokens: z.number().int().nonnegative(),
  totalTokens: z.number().int().nonnegative(),
  estimatedCostUsd: z.number().nonnegative(),
});
export type TokenUsage = z.infer<typeof TokenUsageSchema>;

export const RetrievalTraceSchema = z.object({
  id: z.string().min(1),
  query: z.string().min(1),
  documentIds: z.array(z.string()),
  strategy: StrategyConfigSchema,
  answer: z.string(),
  abstained: z.boolean(),
  abstentionReason: z.string().nullable(),
  topConfidenceScore: z.number(),
  citedChunkIndices: z.array(z.number().int().min(1)),
  retrievedChunks: z.array(RetrievedChunkSchema),
  latencies: StageLatenciesSchema,
  usage: TokenUsageSchema,
  routedProvider: z.string().nullable().optional(),
  routedModel: z.string().nullable().optional(),
  routedVia: z.string().nullable().optional(),
  createdAt: z.string(),
});
export type RetrievalTrace = z.infer<typeof RetrievalTraceSchema>;

export const EvalCaseSchema = z.object({
  id: z.string().min(1),
  question: z.string().min(3),
  expected_answer: z.string(),
  ground_truth_snippet: z.string(),
  expected_page: z.number().int().min(1).nullable().optional().default(null),
  is_unanswerable: z.boolean().default(false),
});
export type EvalCase = z.infer<typeof EvalCaseSchema>;

export const EvalDatasetSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  documentId: z.string().nullable(),
  cases: z.array(EvalCaseSchema),
  createdAt: z.string(),
});
export type EvalDataset = z.infer<typeof EvalDatasetSchema>;

export const JudgeVerdictSchema = z.object({
  groundednessScore: z.number().min(0).max(1),
  citationAccuracyScore: z.number().min(0).max(1),
  hasHallucinatedCitation: z.boolean(),
  rationale: z.string(),
});
export type JudgeVerdict = z.infer<typeof JudgeVerdictSchema>;

export const EvalResultSchema = z.object({
  id: z.string().min(1),
  runId: z.string().min(1),
  caseId: z.string().min(1),
  question: z.string(),
  expectedAnswer: z.string(),
  groundTruthSnippet: z.string(),
  expectedPage: z.number().int().nullable(),
  isUnanswerable: z.boolean(),
  actualAnswer: z.string(),
  abstained: z.boolean(),
  hitAtK: z.boolean(),
  reciprocalRank: z.number().min(0).max(1),
  groundednessScore: z.number().min(0).max(1),
  citationAccuracyScore: z.number().min(0).max(1),
  hasHallucinatedCitation: z.boolean(),
  abstentionCorrect: z.boolean(),
  judgeRationale: z.string(),
  topScore: z.number(),
  latencyMs: z.number().nonnegative(),
  totalTokens: z.number().int().nonnegative(),
  estimatedCostUsd: z.number().nonnegative(),
  retrievedChunkIds: z.array(z.string()),
  retrievedPages: z.array(z.number().int()),
  error: z.string().nullable(),
});
export type EvalResult = z.infer<typeof EvalResultSchema>;

export const EvalSummaryMetricsSchema = z.object({
  totalCases: z.number().int().nonnegative(),
  completedCases: z.number().int().nonnegative(),
  answerableCases: z.number().int().nonnegative(),
  unanswerableCases: z.number().int().nonnegative(),
  hitRateAtK: z.number().min(0).max(1),
  mrr: z.number().min(0).max(1),
  avgGroundedness: z.number().min(0).max(1),
  avgCitationAccuracy: z.number().min(0).max(1),
  abstentionAccuracy: z.number().min(0).max(1),
  latencyP50Ms: z.number().nonnegative(),
  latencyP95Ms: z.number().nonnegative(),
  totalTokens: z.number().int().nonnegative(),
  totalCostUsd: z.number().nonnegative(),
  retrievalMissCount: z.number().int().nonnegative(),
  hallucinatedCitationCount: z.number().int().nonnegative(),
});
export type EvalSummaryMetrics = z.infer<typeof EvalSummaryMetricsSchema>;

export const EvalRunStatusSchema = z.enum(['running', 'completed', 'stopped', 'failed']);
export type EvalRunStatus = z.infer<typeof EvalRunStatusSchema>;

export const EvalRunSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  datasetId: z.string().min(1),
  datasetName: z.string().min(1),
  documentIds: z.array(z.string()),
  strategy: StrategyConfigSchema,
  status: EvalRunStatusSchema,
  summary: EvalSummaryMetricsSchema,
  startedAt: z.string(),
  completedAt: z.string().nullable(),
});
export type EvalRun = z.infer<typeof EvalRunSchema>;

export const IngestionStageSchema = z.enum([
  'hashing',
  'parsing',
  'chunking',
  'embedding',
  'indexing',
  'complete',
  'deduplicated',
  'cancelled',
  'error',
]);
export type IngestionStage = z.infer<typeof IngestionStageSchema>;

export interface IngestionProgressEvent {
  stage: IngestionStage;
  fileName: string;
  message: string;
  currentPage?: number;
  totalPages?: number;
  chunkCount: number;
  currentBatch?: number;
  totalBatches?: number;
  elapsedMs: number;
  throughputChunksPerSec: number;
  documentId?: string;
}

export interface CorpusStats {
  documents: number;
  chunks: number;
  queryTraces: number;
  evalDatasets: number;
  evalRuns: number;
  evalResults: number;
}

export type DbAdapterKind = 'supabase_pgvector' | 'indexeddb';

export interface DbAdapterStatus {
  kind: DbAdapterKind;
  label: string;
  connected: boolean;
  endpointHint: string;
  error?: string;
}

export const RerankItemSchema = z.object({
  chunkId: z.string(),
  score: z.number().min(0).max(1),
  rationale: z.string(),
});
export type RerankItem = z.infer<typeof RerankItemSchema>;

export const RerankResponseSchema = z.object({
  scores: z.array(RerankItemSchema),
  usage: z
    .object({
      promptTokens: z.number().int().nonnegative(),
      completionTokens: z.number().int().nonnegative(),
    })
    .optional(),
});
export type RerankResponse = z.infer<typeof RerankResponseSchema>;
