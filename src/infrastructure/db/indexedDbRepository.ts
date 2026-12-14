import { CorpusSearchIndex } from '../../core/rag/searchIndex';
import type {
  Chunk,
  CorpusStats,
  DbAdapterStatus,
  Document,
  EvalDataset,
  EvalResult,
  EvalRun,
  RetrievalTrace,
  RetrievedChunk,
} from '../../domain/schemas';
import type { HybridSearchParams, IRagRepository } from './repository';

const DB_NAME = 'strata_rag_workbench_v1';
const DB_VERSION = 1;

const STORES = {
  documents: 'documents',
  chunks: 'chunks',
  queryTraces: 'query_traces',
  evalDatasets: 'eval_datasets',
  evalRuns: 'eval_runs',
  evalResults: 'eval_results',
} as const;

function requestToPromise<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('IndexedDB request failed'));
  });
}

function transactionComplete(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed'));
    tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'));
  });
}

export class IndexedDbRepository implements IRagRepository {
  private dbPromise: Promise<IDBDatabase> | null = null;
  private searchIndex: CorpusSearchIndex | null = null;
  private searchIndexPromise: Promise<CorpusSearchIndex> | null = null;
  private indexGeneration = 0;

  private invalidateSearchIndex(): void {
    this.indexGeneration += 1;
    this.searchIndex = null;
    this.searchIndexPromise = null;
  }

  private async ensureSearchIndex(): Promise<CorpusSearchIndex> {
    if (this.searchIndex) return this.searchIndex;
    if (this.searchIndexPromise) return this.searchIndexPromise;

    const gen = this.indexGeneration;
    this.searchIndexPromise = (async () => {
      const db = await this.openDb();
      const tx = db.transaction([STORES.documents, STORES.chunks], 'readonly');
      const [docs, chunks] = await Promise.all([
        requestToPromise(tx.objectStore(STORES.documents).getAll()) as Promise<Document[]>,
        requestToPromise(tx.objectStore(STORES.chunks).getAll()) as Promise<Chunk[]>,
      ]);

      const titleMap = new Map<string, string>();
      for (let i = 0; i < docs.length; i++) {
        titleMap.set(docs[i].id, docs[i].title);
      }

      const built = new CorpusSearchIndex(chunks, titleMap);
      if (gen === this.indexGeneration) {
        this.searchIndex = built;
      }
      return built;
    })();

    try {
      return await this.searchIndexPromise;
    } finally {
      if (gen === this.indexGeneration) {
        this.searchIndexPromise = null;
      }
    }
  }

  private openDb(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;

    this.dbPromise = new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') {
        reject(new Error('Browser IndexedDB is unavailable in this environment.'));
        return;
      }

      const openReq = indexedDB.open(DB_NAME, DB_VERSION);

      openReq.onupgradeneeded = () => {
        const db = openReq.result;

        if (!db.objectStoreNames.contains(STORES.documents)) {
          const docStore = db.createObjectStore(STORES.documents, { keyPath: 'id' });
          docStore.createIndex('by_content_hash', 'contentHash', { unique: true });
          docStore.createIndex('by_updated_at', 'updatedAt', { unique: false });
        }

        if (!db.objectStoreNames.contains(STORES.chunks)) {
          const chunkStore = db.createObjectStore(STORES.chunks, { keyPath: 'id' });
          chunkStore.createIndex('by_document_id', 'documentId', { unique: false });
        }

        if (!db.objectStoreNames.contains(STORES.queryTraces)) {
          const traceStore = db.createObjectStore(STORES.queryTraces, { keyPath: 'id' });
          traceStore.createIndex('by_created_at', 'createdAt', { unique: false });
        }

        if (!db.objectStoreNames.contains(STORES.evalDatasets)) {
          db.createObjectStore(STORES.evalDatasets, { keyPath: 'id' });
        }

        if (!db.objectStoreNames.contains(STORES.evalRuns)) {
          const runStore = db.createObjectStore(STORES.evalRuns, { keyPath: 'id' });
          runStore.createIndex('by_started_at', 'startedAt', { unique: false });
        }

        if (!db.objectStoreNames.contains(STORES.evalResults)) {
          const resStore = db.createObjectStore(STORES.evalResults, { keyPath: 'id' });
          resStore.createIndex('by_run_id', 'runId', { unique: false });
        }
      };

      openReq.onsuccess = () => resolve(openReq.result);
      openReq.onerror = () => reject(openReq.error ?? new Error('Failed to open IndexedDB'));
    });

    return this.dbPromise;
  }

  async getStatus(): Promise<DbAdapterStatus> {
    try {
      await this.openDb();
      return {
        kind: 'indexeddb',
        label: 'Local IndexedDB',
        connected: true,
        endpointHint: `indexeddb://${DB_NAME} (v${DB_VERSION})`,
      };
    } catch (err) {
      return {
        kind: 'indexeddb',
        label: 'Local IndexedDB',
        connected: false,
        endpointHint: DB_NAME,
        error: err instanceof Error ? err.message : 'IndexedDB initialization error',
      };
    }
  }

  async getStats(): Promise<CorpusStats> {
    const db = await this.openDb();
    const storeList = Object.values(STORES);
    const tx = db.transaction(storeList, 'readonly');

    const [documents, chunks, queryTraces, evalDatasets, evalRuns, evalResults] = await Promise.all([
      requestToPromise(tx.objectStore(STORES.documents).count()),
      requestToPromise(tx.objectStore(STORES.chunks).count()),
      requestToPromise(tx.objectStore(STORES.queryTraces).count()),
      requestToPromise(tx.objectStore(STORES.evalDatasets).count()),
      requestToPromise(tx.objectStore(STORES.evalRuns).count()),
      requestToPromise(tx.objectStore(STORES.evalResults).count()),
    ]);

    return { documents, chunks, queryTraces, evalDatasets, evalRuns, evalResults };
  }

  async listDocuments(): Promise<Document[]> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.documents, 'readonly');
    const docs = (await requestToPromise(tx.objectStore(STORES.documents).getAll())) as Document[];
    // Warm in-memory search index asynchronously so the first query avoids IDB deserialization
    if (docs.length > 0 && !this.searchIndex && !this.searchIndexPromise) {
      void this.ensureSearchIndex().catch(() => {});
    }
    return docs.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  }

  async getDocumentById(id: string): Promise<Document | null> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.documents, 'readonly');
    const doc = (await requestToPromise(tx.objectStore(STORES.documents).get(id))) as Document | undefined;
    return doc ?? null;
  }

  async findDocumentByHash(contentHash: string): Promise<Document | null> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.documents, 'readonly');
    const idx = tx.objectStore(STORES.documents).index('by_content_hash');
    const doc = (await requestToPromise(idx.get(contentHash))) as Document | undefined;
    return doc ?? null;
  }

  async saveDocumentWithChunks(document: Document, chunks: Chunk[]): Promise<void> {
    const db = await this.openDb();
    const tx = db.transaction([STORES.documents, STORES.chunks], 'readwrite');
    tx.objectStore(STORES.documents).put(document);
    const chunkStore = tx.objectStore(STORES.chunks);
    for (const chunk of chunks) {
      chunkStore.put(chunk);
    }
    await transactionComplete(tx);
    this.invalidateSearchIndex();
    // Eagerly rebuild compact in-memory index in background right after ingestion
    void this.ensureSearchIndex().catch(() => {});
  }

  async replaceDocumentChunks(document: Document, chunks: Chunk[]): Promise<void> {
    const db = await this.openDb();
    const existing = await this.listChunksByDocument(document.id);
    const tx = db.transaction([STORES.documents, STORES.chunks], 'readwrite');
    const chunkStore = tx.objectStore(STORES.chunks);
    for (const old of existing) {
      chunkStore.delete(old.id);
    }
    for (const chunk of chunks) {
      chunkStore.put(chunk);
    }
    tx.objectStore(STORES.documents).put(document);
    await transactionComplete(tx);
    this.invalidateSearchIndex();
    void this.ensureSearchIndex().catch(() => {});
  }

  async deleteDocument(documentId: string): Promise<void> {
    const db = await this.openDb();
    const chunks = await this.listChunksByDocument(documentId);
    const tx = db.transaction([STORES.documents, STORES.chunks], 'readwrite');
    tx.objectStore(STORES.documents).delete(documentId);
    const chunkStore = tx.objectStore(STORES.chunks);
    for (const chunk of chunks) {
      chunkStore.delete(chunk.id);
    }
    await transactionComplete(tx);
    this.invalidateSearchIndex();
  }

  async listChunksByDocument(documentId: string): Promise<Chunk[]> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.chunks, 'readonly');
    const idx = tx.objectStore(STORES.chunks).index('by_document_id');
    const chunks = (await requestToPromise(idx.getAll(documentId))) as Chunk[];
    return chunks.sort((a, b) => a.chunkIndex - b.chunkIndex);
  }

  async hybridSearch(params: HybridSearchParams): Promise<RetrievedChunk[]> {
    const index = await this.ensureSearchIndex();
    return index.search({
      query: params.query,
      queryEmbedding: params.queryEmbedding,
      documentIds: params.documentIds,
      mode: params.mode,
      topK: params.topK,
      rrfK: params.rrfK,
    });
  }

  async saveTrace(trace: RetrievalTrace): Promise<void> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.queryTraces, 'readwrite');
    tx.objectStore(STORES.queryTraces).put(trace);
    await transactionComplete(tx);
  }

  /**
   * O(limit) reverse B-Tree cursor scan over by_created_at index.
   * Avoids O(T log T) full-store deserialization and sorting.
   */
  async listTraces(limit = 50): Promise<RetrievalTrace[]> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.queryTraces, 'readonly');
    const idx = tx.objectStore(STORES.queryTraces).index('by_created_at');

    return new Promise((resolve, reject) => {
      const results: RetrievalTrace[] = [];
      const req = idx.openCursor(null, 'prev');

      req.onsuccess = () => {
        const cursor = req.result;
        if (!cursor || results.length >= limit) {
          resolve(results);
          return;
        }
        results.push(cursor.value as RetrievalTrace);
        cursor.continue();
      };
      req.onerror = () => reject(req.error ?? new Error('Failed to paginate query traces'));
    });
  }

  async deleteTrace(traceId: string): Promise<void> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.queryTraces, 'readwrite');
    tx.objectStore(STORES.queryTraces).delete(traceId);
    await transactionComplete(tx);
  }

  async listEvalDatasets(): Promise<EvalDataset[]> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.evalDatasets, 'readonly');
    const sets = (await requestToPromise(tx.objectStore(STORES.evalDatasets).getAll())) as EvalDataset[];
    return sets.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  }

  async saveEvalDataset(dataset: EvalDataset): Promise<void> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.evalDatasets, 'readwrite');
    tx.objectStore(STORES.evalDatasets).put(dataset);
    await transactionComplete(tx);
  }

  async deleteEvalDataset(datasetId: string): Promise<void> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.evalDatasets, 'readwrite');
    tx.objectStore(STORES.evalDatasets).delete(datasetId);
    await transactionComplete(tx);
  }

  async listEvalRuns(): Promise<EvalRun[]> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.evalRuns, 'readonly');
    const runs = (await requestToPromise(tx.objectStore(STORES.evalRuns).getAll())) as EvalRun[];
    return runs.sort((a, b) => b.startedAt.localeCompare(a.startedAt));
  }

  async saveEvalRun(run: EvalRun): Promise<void> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.evalRuns, 'readwrite');
    tx.objectStore(STORES.evalRuns).put(run);
    await transactionComplete(tx);
  }

  async deleteEvalRun(runId: string): Promise<void> {
    const db = await this.openDb();
    const existingResults = await this.listEvalResultsByRun(runId);
    const tx = db.transaction([STORES.evalRuns, STORES.evalResults], 'readwrite');
    tx.objectStore(STORES.evalRuns).delete(runId);
    const resStore = tx.objectStore(STORES.evalResults);
    for (const r of existingResults) {
      resStore.delete(r.id);
    }
    await transactionComplete(tx);
  }

  async listEvalResultsByRun(runId: string): Promise<EvalResult[]> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.evalResults, 'readonly');
    const idx = tx.objectStore(STORES.evalResults).index('by_run_id');
    return (await requestToPromise(idx.getAll(runId))) as EvalResult[];
  }

  async saveEvalResult(result: EvalResult): Promise<void> {
    const db = await this.openDb();
    const tx = db.transaction(STORES.evalResults, 'readwrite');
    tx.objectStore(STORES.evalResults).put(result);
    await transactionComplete(tx);
  }
}
