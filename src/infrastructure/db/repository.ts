import type {
  Chunk,
  CorpusStats,
  DbAdapterStatus,
  Document,
  EvalDataset,
  EvalResult,
  EvalRun,
  RetrievalMode,
  RetrievalTrace,
  RetrievedChunk,
} from '../../domain/schemas';

export interface HybridSearchParams {
  query: string;
  queryEmbedding: number[];
  documentIds: string[];
  mode: RetrievalMode;
  topK: number;
  rrfK: number;
}

export interface IRagRepository {
  getStatus(): Promise<DbAdapterStatus>;
  getStats(): Promise<CorpusStats>;

  // Documents
  listDocuments(): Promise<Document[]>;
  getDocumentById(id: string): Promise<Document | null>;
  findDocumentByHash(contentHash: string): Promise<Document | null>;
  saveDocumentWithChunks(document: Document, chunks: Chunk[]): Promise<void>;
  replaceDocumentChunks(document: Document, chunks: Chunk[]): Promise<void>;
  deleteDocument(documentId: string): Promise<void>;

  // Chunks & Hybrid Search
  listChunksByDocument(documentId: string): Promise<Chunk[]>;
  hybridSearch(params: HybridSearchParams): Promise<RetrievedChunk[]>;

  // Query Observability Traces
  saveTrace(trace: RetrievalTrace): Promise<void>;
  listTraces(limit?: number): Promise<RetrievalTrace[]>;
  deleteTrace(traceId: string): Promise<void>;

  // Evaluation Datasets, Runs & Results
  listEvalDatasets(): Promise<EvalDataset[]>;
  saveEvalDataset(dataset: EvalDataset): Promise<void>;
  deleteEvalDataset(datasetId: string): Promise<void>;

  listEvalRuns(): Promise<EvalRun[]>;
  saveEvalRun(run: EvalRun): Promise<void>;
  deleteEvalRun(runId: string): Promise<void>;

  listEvalResultsByRun(runId: string): Promise<EvalResult[]>;
  saveEvalResult(result: EvalResult): Promise<void>;
}
