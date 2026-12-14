import { createClient, type SupabaseClient } from '@supabase/supabase-js';
import type {
  Chunk,
  CorpusStats,
  DbAdapterStatus,
  Document,
  EvalDataset,
  EvalResult,
  EvalRun,
  ParsedPage,
  RetrievalTrace,
  RetrievedChunk,
  StageLatencies,
  StrategyConfig,
  TokenUsage,
  EvalSummaryMetrics,
  EvalCase,
} from '../../domain/schemas';
import type { HybridSearchParams, IRagRepository } from './repository';

interface DocumentRow {
  id: string;
  title: string;
  file_name: string;
  source_type: Document['sourceType'];
  content_hash: string;
  byte_size: number;
  page_count: number;
  chunk_count: number;
  total_tokens: number;
  chunking_strategy: Document['chunkingStrategy'];
  chunk_size: number;
  chunk_overlap: number;
  raw_pages: ParsedPage[];
  created_at: string;
  updated_at: string;
}

interface ChunkRow {
  id: string;
  document_id: string;
  chunk_index: number;
  page_number: number;
  section_header: string;
  content: string;
  token_count: number;
  char_start: number;
  char_end: number;
  overlap_start: number;
  overlap_end: number;
  strategy: Chunk['strategy'];
  embedding: number[] | string;
  created_at: string;
}

interface HybridRpcRow {
  chunk_id: string;
  document_id: string;
  document_title: string;
  chunk_index: number;
  page_number: number;
  section_header: string;
  content: string;
  token_count: number;
  cosine_score: number | null;
  bm25_score: number | null;
  rrf_score: number | null;
  dense_rank: number | null;
  sparse_rank: number | null;
}

interface QueryTraceRow {
  id: string;
  query: string;
  document_ids: string[];
  strategy: StrategyConfig;
  answer: string;
  abstained: boolean;
  abstention_reason: string | null;
  top_confidence_score: number;
  cited_chunk_indices: number[];
  retrieved_chunks: RetrievedChunk[];
  latencies: StageLatencies;
  usage: TokenUsage;
  created_at: string;
}

interface EvalDatasetRow {
  id: string;
  name: string;
  document_id: string | null;
  cases: EvalCase[];
  created_at: string;
}

interface EvalRunRow {
  id: string;
  name: string;
  dataset_id: string;
  dataset_name: string;
  document_ids: string[];
  strategy: StrategyConfig;
  status: EvalRun['status'];
  summary: EvalSummaryMetrics;
  started_at: string;
  completed_at: string | null;
}

interface EvalResultRow {
  id: string;
  run_id: string;
  case_id: string;
  question: string;
  expected_answer: string;
  ground_truth_snippet: string;
  expected_page: number | null;
  is_unanswerable: boolean;
  actual_answer: string;
  abstained: boolean;
  hit_at_k: boolean;
  reciprocal_rank: number;
  groundedness_score: number;
  citation_accuracy_score: number;
  has_hallucinated_citation: boolean;
  abstention_correct: boolean;
  judge_rationale: string;
  top_score: number;
  latency_ms: number;
  total_tokens: number;
  estimated_cost_usd: number;
  retrieved_chunk_ids: string[];
  retrieved_pages: number[];
  error: string | null;
}

function parseVectorColumn(raw: number[] | string): number[] {
  if (Array.isArray(raw)) return raw;
  const trimmed = raw.replace(/^\[|\]$/g, '').trim();
  if (!trimmed) return [];
  return trimmed.split(',').map((n) => Number.parseFloat(n));
}

function mapDocFromRow(row: DocumentRow): Document {
  return {
    id: row.id,
    title: row.title,
    fileName: row.file_name,
    sourceType: row.source_type,
    contentHash: row.content_hash,
    byteSize: row.byte_size,
    pageCount: row.page_count,
    chunkCount: row.chunk_count,
    totalTokens: row.total_tokens,
    chunkingStrategy: row.chunking_strategy,
    chunkSize: row.chunk_size,
    chunkOverlap: row.chunk_overlap,
    rawPages: row.raw_pages ?? [],
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  };
}

function mapDocToRow(doc: Document): DocumentRow {
  return {
    id: doc.id,
    title: doc.title,
    file_name: doc.fileName,
    source_type: doc.sourceType,
    content_hash: doc.contentHash,
    byte_size: doc.byteSize,
    page_count: doc.pageCount,
    chunk_count: doc.chunkCount,
    total_tokens: doc.totalTokens,
    chunking_strategy: doc.chunkingStrategy,
    chunk_size: doc.chunkSize,
    chunk_overlap: doc.chunkOverlap,
    raw_pages: doc.rawPages,
    created_at: doc.createdAt,
    updated_at: doc.updatedAt,
  };
}

function mapChunkToRow(chunk: Chunk): ChunkRow {
  return {
    id: chunk.id,
    document_id: chunk.documentId,
    chunk_index: chunk.chunkIndex,
    page_number: chunk.pageNumber,
    section_header: chunk.sectionHeader,
    content: chunk.content,
    token_count: chunk.tokenCount,
    char_start: chunk.charStart,
    char_end: chunk.charEnd,
    overlap_start: chunk.overlapStart,
    overlap_end: chunk.overlapEnd,
    strategy: chunk.strategy,
    embedding: `[${chunk.embedding.join(',')}]`,
    created_at: chunk.createdAt,
  };
}

function mapChunkFromRow(row: ChunkRow): Chunk {
  return {
    id: row.id,
    documentId: row.document_id,
    chunkIndex: row.chunk_index,
    pageNumber: row.page_number,
    sectionHeader: row.section_header,
    content: row.content,
    tokenCount: row.token_count,
    charStart: row.char_start,
    charEnd: row.char_end,
    overlapStart: row.overlap_start,
    overlapEnd: row.overlap_end,
    strategy: row.strategy,
    embedding: parseVectorColumn(row.embedding),
    createdAt: row.created_at,
  };
}

export class SupabasePgVectorRepository implements IRagRepository {
  private readonly client: SupabaseClient;
  private readonly url: string;

  constructor(supabaseUrl: string, supabaseAnonKey: string) {
    this.url = supabaseUrl;
    this.client = createClient(supabaseUrl, supabaseAnonKey, {
      auth: { persistSession: false },
    });
  }

  async getStatus(): Promise<DbAdapterStatus> {
    try {
      const { error } = await this.client.from('documents').select('id', { count: 'exact', head: true });
      if (error) {
        return {
          kind: 'supabase_pgvector',
          label: 'PostgreSQL + pgvector',
          connected: false,
          endpointHint: new URL(this.url).host,
          error: error.message,
        };
      }
      return {
        kind: 'supabase_pgvector',
        label: 'PostgreSQL + pgvector',
        connected: true,
        endpointHint: new URL(this.url).host,
      };
    } catch (err) {
      return {
        kind: 'supabase_pgvector',
        label: 'PostgreSQL + pgvector',
        connected: false,
        endpointHint: this.url,
        error: err instanceof Error ? err.message : 'Supabase connection error',
      };
    }
  }

  async getStats(): Promise<CorpusStats> {
    const tables = [
      'documents',
      'chunks',
      'query_traces',
      'eval_datasets',
      'eval_runs',
      'eval_results',
    ] as const;

    const counts = await Promise.all(
      tables.map(async (table) => {
        const { count, error } = await this.client
          .from(table)
          .select('*', { count: 'exact', head: true });
        if (error) throw new Error(`Supabase count(${table}) failed: ${error.message}`);
        return count ?? 0;
      })
    );

    return {
      documents: counts[0],
      chunks: counts[1],
      queryTraces: counts[2],
      evalDatasets: counts[3],
      evalRuns: counts[4],
      evalResults: counts[5],
    };
  }

  async listDocuments(): Promise<Document[]> {
    const { data, error } = await this.client
      .from('documents')
      .select('*')
      .order('updated_at', { ascending: false });
    if (error) throw new Error(`Failed to list documents: ${error.message}`);
    return ((data ?? []) as DocumentRow[]).map(mapDocFromRow);
  }

  async getDocumentById(id: string): Promise<Document | null> {
    const { data, error } = await this.client
      .from('documents')
      .select('*')
      .eq('id', id)
      .maybeSingle();
    if (error) throw new Error(`Failed to fetch document: ${error.message}`);
    return data ? mapDocFromRow(data as DocumentRow) : null;
  }

  async findDocumentByHash(contentHash: string): Promise<Document | null> {
    const { data, error } = await this.client
      .from('documents')
      .select('*')
      .eq('content_hash', contentHash)
      .maybeSingle();
    if (error) throw new Error(`Hash lookup failed: ${error.message}`);
    return data ? mapDocFromRow(data as DocumentRow) : null;
  }

  async saveDocumentWithChunks(document: Document, chunks: Chunk[]): Promise<void> {
    const { error: docErr } = await this.client.from('documents').upsert(mapDocToRow(document));
    if (docErr) throw new Error(`Failed to insert document: ${docErr.message}`);

    if (chunks.length > 0) {
      const batchSize = 100;
      for (let i = 0; i < chunks.length; i += batchSize) {
        const slice = chunks.slice(i, i + batchSize).map(mapChunkToRow);
        const { error: chunkErr } = await this.client.from('chunks').upsert(slice);
        if (chunkErr) throw new Error(`Failed to insert chunks batch: ${chunkErr.message}`);
      }
    }
  }

  async replaceDocumentChunks(document: Document, chunks: Chunk[]): Promise<void> {
    const { error: delErr } = await this.client
      .from('chunks')
      .delete()
      .eq('document_id', document.id);
    if (delErr) throw new Error(`Failed to clear old chunks: ${delErr.message}`);
    await this.saveDocumentWithChunks(document, chunks);
  }

  async deleteDocument(documentId: string): Promise<void> {
    const { error } = await this.client.from('documents').delete().eq('id', documentId);
    if (error) throw new Error(`Failed to delete document: ${error.message}`);
  }

  async listChunksByDocument(documentId: string): Promise<Chunk[]> {
    const { data, error } = await this.client
      .from('chunks')
      .select('*')
      .eq('document_id', documentId)
      .order('chunk_index', { ascending: true });
    if (error) throw new Error(`Failed to list chunks: ${error.message}`);
    return ((data ?? []) as ChunkRow[]).map(mapChunkFromRow);
  }

  async hybridSearch(params: HybridSearchParams): Promise<RetrievedChunk[]> {
    const { data, error } = await this.client.rpc('match_chunks_hybrid', {
      query_text: params.query,
      query_embedding: `[${params.queryEmbedding.join(',')}]`,
      filter_document_ids: params.documentIds.length > 0 ? params.documentIds : null,
      match_count: params.topK,
      rrf_k: params.rrfK,
      retrieval_mode: params.mode,
    });

    if (error) {
      throw new Error(`Supabase match_chunks_hybrid RPC failed: ${error.message}`);
    }

    const rows = (data ?? []) as HybridRpcRow[];
    const maxBm25 = rows.reduce((max, r) => Math.max(max, r.bm25_score ?? 0), 1e-6);

    return rows.map((row, idx) => {
      const cosine = row.cosine_score !== null ? Math.max(0, Math.min(1, row.cosine_score)) : 0;
      const normBm25 = row.bm25_score !== null ? Math.min(1, row.bm25_score / Math.max(maxBm25, 1)) : 0;
      const effectiveScore =
        params.mode === 'dense'
          ? cosine
          : params.mode === 'bm25'
            ? normBm25
            : row.cosine_score !== null && row.bm25_score !== null
              ? Math.min(1, cosine * 0.78 + normBm25 * 0.22)
              : cosine || normBm25 * 0.85;

      return {
        chunkId: row.chunk_id,
        documentId: row.document_id,
        documentTitle: row.document_title,
        chunkIndex: row.chunk_index,
        citationIndex: idx + 1,
        pageNumber: row.page_number,
        sectionHeader: row.section_header,
        content: row.content,
        tokenCount: row.token_count,
        cosineScore: row.cosine_score,
        bm25Score: row.bm25_score,
        rrfScore: row.rrf_score,
        rerankScore: null,
        rerankRationale: null,
        denseRank: row.dense_rank,
        sparseRank: row.sparse_rank,
        effectiveScore: Number(effectiveScore.toFixed(4)),
      };
    });
  }

  async saveTrace(trace: RetrievalTrace): Promise<void> {
    const row: QueryTraceRow = {
      id: trace.id,
      query: trace.query,
      document_ids: trace.documentIds,
      strategy: trace.strategy,
      answer: trace.answer,
      abstained: trace.abstained,
      abstention_reason: trace.abstentionReason,
      top_confidence_score: trace.topConfidenceScore,
      cited_chunk_indices: trace.citedChunkIndices,
      retrieved_chunks: trace.retrievedChunks,
      latencies: trace.latencies,
      usage: trace.usage,
      created_at: trace.createdAt,
    };
    const { error } = await this.client.from('query_traces').upsert(row);
    if (error) throw new Error(`Failed to persist trace: ${error.message}`);
  }

  async listTraces(limit = 50): Promise<RetrievalTrace[]> {
    const { data, error } = await this.client
      .from('query_traces')
      .select('*')
      .order('created_at', { ascending: false })
      .limit(limit);
    if (error) throw new Error(`Failed to list traces: ${error.message}`);
    return ((data ?? []) as QueryTraceRow[]).map((row) => ({
      id: row.id,
      query: row.query,
      documentIds: row.document_ids,
      strategy: row.strategy,
      answer: row.answer,
      abstained: row.abstained,
      abstentionReason: row.abstention_reason,
      topConfidenceScore: row.top_confidence_score,
      citedChunkIndices: row.cited_chunk_indices,
      retrievedChunks: row.retrieved_chunks,
      latencies: row.latencies,
      usage: row.usage,
      createdAt: row.created_at,
    }));
  }

  async deleteTrace(traceId: string): Promise<void> {
    const { error } = await this.client.from('query_traces').delete().eq('id', traceId);
    if (error) throw new Error(`Failed to delete trace: ${error.message}`);
  }

  async listEvalDatasets(): Promise<EvalDataset[]> {
    const { data, error } = await this.client
      .from('eval_datasets')
      .select('*')
      .order('created_at', { ascending: false });
    if (error) throw new Error(`Failed to list eval datasets: ${error.message}`);
    return ((data ?? []) as EvalDatasetRow[]).map((r) => ({
      id: r.id,
      name: r.name,
      documentId: r.document_id,
      cases: r.cases,
      createdAt: r.created_at,
    }));
  }

  async saveEvalDataset(dataset: EvalDataset): Promise<void> {
    const row: EvalDatasetRow = {
      id: dataset.id,
      name: dataset.name,
      document_id: dataset.documentId,
      cases: dataset.cases,
      created_at: dataset.createdAt,
    };
    const { error } = await this.client.from('eval_datasets').upsert(row);
    if (error) throw new Error(`Failed to save eval dataset: ${error.message}`);
  }

  async deleteEvalDataset(datasetId: string): Promise<void> {
    const { error } = await this.client.from('eval_datasets').delete().eq('id', datasetId);
    if (error) throw new Error(`Failed to delete eval dataset: ${error.message}`);
  }

  async listEvalRuns(): Promise<EvalRun[]> {
    const { data, error } = await this.client
      .from('eval_runs')
      .select('*')
      .order('started_at', { ascending: false });
    if (error) throw new Error(`Failed to list eval runs: ${error.message}`);
    return ((data ?? []) as EvalRunRow[]).map((r) => ({
      id: r.id,
      name: r.name,
      datasetId: r.dataset_id,
      datasetName: r.dataset_name,
      documentIds: r.document_ids,
      strategy: r.strategy,
      status: r.status,
      summary: r.summary,
      startedAt: r.started_at,
      completedAt: r.completed_at,
    }));
  }

  async saveEvalRun(run: EvalRun): Promise<void> {
    const row: EvalRunRow = {
      id: run.id,
      name: run.name,
      dataset_id: run.datasetId,
      dataset_name: run.datasetName,
      document_ids: run.documentIds,
      strategy: run.strategy,
      status: run.status,
      summary: run.summary,
      started_at: run.startedAt,
      completed_at: run.completedAt,
    };
    const { error } = await this.client.from('eval_runs').upsert(row);
    if (error) throw new Error(`Failed to save eval run: ${error.message}`);
  }

  async deleteEvalRun(runId: string): Promise<void> {
    const { error } = await this.client.from('eval_runs').delete().eq('id', runId);
    if (error) throw new Error(`Failed to delete eval run: ${error.message}`);
  }

  async listEvalResultsByRun(runId: string): Promise<EvalResult[]> {
    const { data, error } = await this.client
      .from('eval_results')
      .select('*')
      .eq('run_id', runId);
    if (error) throw new Error(`Failed to list eval results: ${error.message}`);
    return ((data ?? []) as EvalResultRow[]).map((r) => ({
      id: r.id,
      runId: r.run_id,
      caseId: r.case_id,
      question: r.question,
      expectedAnswer: r.expected_answer,
      groundTruthSnippet: r.ground_truth_snippet,
      expectedPage: r.expected_page,
      isUnanswerable: r.is_unanswerable,
      actualAnswer: r.actual_answer,
      abstained: r.abstained,
      hitAtK: r.hit_at_k,
      reciprocalRank: r.reciprocal_rank,
      groundednessScore: r.groundedness_score,
      citationAccuracyScore: r.citation_accuracy_score,
      hasHallucinatedCitation: r.has_hallucinated_citation,
      abstentionCorrect: r.abstention_correct,
      judgeRationale: r.judge_rationale,
      topScore: r.top_score,
      latencyMs: r.latency_ms,
      totalTokens: r.total_tokens,
      estimatedCostUsd: r.estimated_cost_usd,
      retrievedChunkIds: r.retrieved_chunk_ids,
      retrievedPages: r.retrieved_pages,
      error: r.error,
    }));
  }

  async saveEvalResult(result: EvalResult): Promise<void> {
    const row: EvalResultRow = {
      id: result.id,
      run_id: result.runId,
      case_id: result.caseId,
      question: result.question,
      expected_answer: result.expectedAnswer,
      ground_truth_snippet: result.groundTruthSnippet,
      expected_page: result.expectedPage,
      is_unanswerable: result.isUnanswerable,
      actual_answer: result.actualAnswer,
      abstained: result.abstained,
      hit_at_k: result.hitAtK,
      reciprocal_rank: result.reciprocalRank,
      groundedness_score: result.groundednessScore,
      citation_accuracy_score: result.citationAccuracyScore,
      has_hallucinated_citation: result.hasHallucinatedCitation,
      abstention_correct: result.abstentionCorrect,
      judge_rationale: result.judgeRationale,
      top_score: result.topScore,
      latency_ms: result.latencyMs,
      total_tokens: result.totalTokens,
      estimated_cost_usd: result.estimatedCostUsd,
      retrieved_chunk_ids: result.retrievedChunkIds,
      retrieved_pages: result.retrievedPages,
      error: result.error,
    };
    const { error } = await this.client.from('eval_results').upsert(row);
    if (error) throw new Error(`Failed to save eval result: ${error.message}`);
  }
}
