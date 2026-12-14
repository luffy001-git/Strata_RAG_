import type {
  Chunk,
  ChunkingStrategy,
  Document,
  IngestionProgressEvent,
} from '../../domain/schemas';
import { routeEmbedTexts } from '../../infrastructure/llm/routerService';
import type { IRagRepository } from '../../infrastructure/db/repository';
import { runChunker } from '../rag/chunkers';
import { computeSha256Hex, generateId } from './hash';
import { parseDocumentFile } from './parser';

export interface IngestDocumentParams {
  file: File;
  repository: IRagRepository;
  chunkingStrategy: ChunkingStrategy;
  chunkSize: number;
  chunkOverlap: number;
  semanticDropThreshold?: number;
  onProgress: (event: IngestionProgressEvent) => void;
  signal?: AbortSignal;
}

export interface IngestDocumentResult {
  document: Document;
  chunks: Chunk[];
  deduplicated: boolean;
}

function calcThroughput(chunkCount: number, elapsedMs: number): number {
  if (elapsedMs <= 0 || chunkCount <= 0) return 0;
  return Number(((chunkCount / elapsedMs) * 1000).toFixed(1));
}

export async function ingestDocumentPipeline(
  params: IngestDocumentParams
): Promise<IngestDocumentResult> {
  const {
    file,
    repository,
    chunkingStrategy,
    chunkSize,
    chunkOverlap,
    semanticDropThreshold = 0.72,
    onProgress,
    signal,
  } = params;

  const startMs = performance.now();
  const elapsed = () => Math.round(performance.now() - startMs);

  // Stage 1: Hashing for idempotent deduplication
  onProgress({
    stage: 'hashing',
    fileName: file.name,
    message: 'Computing SHA-256 content digest for idempotent deduplication…',
    chunkCount: 0,
    elapsedMs: elapsed(),
    throughputChunksPerSec: 0,
  });

  const rawBuffer = await file.arrayBuffer();
  if (signal?.aborted) {
    throw new DOMException('Ingestion cancelled', 'AbortError');
  }

  const contentHash = await computeSha256Hex(rawBuffer);
  const existingDoc = await repository.findDocumentByHash(contentHash);
  if (existingDoc) {
    const existingChunks = await repository.listChunksByDocument(existingDoc.id);
    onProgress({
      stage: 'deduplicated',
      fileName: file.name,
      message: `Duplicate content detected (SHA-256 ${contentHash.slice(0, 12)}…). Skipped re-embedding.`,
      chunkCount: existingChunks.length,
      elapsedMs: elapsed(),
      throughputChunksPerSec: calcThroughput(existingChunks.length, elapsed()),
      documentId: existingDoc.id,
    });
    return {
      document: existingDoc,
      chunks: existingChunks,
      deduplicated: true,
    };
  }

  // Stage 2: Parsing Pages
  onProgress({
    stage: 'parsing',
    fileName: file.name,
    message: 'Extracting page structure, headings, and text layer…',
    currentPage: 0,
    totalPages: 1,
    chunkCount: 0,
    elapsedMs: elapsed(),
    throughputChunksPerSec: 0,
  });

  const { result: parsed } = await parseDocumentFile(
    file,
    (currentPage, totalPages) => {
      onProgress({
        stage: 'parsing',
        fileName: file.name,
        message: `Parsing page ${currentPage} of ${totalPages}…`,
        currentPage,
        totalPages,
        chunkCount: 0,
        elapsedMs: elapsed(),
        throughputChunksPerSec: 0,
      });
    },
    signal
  );

  // Stage 3: Chunking
  const docId = generateId('doc');
  onProgress({
    stage: 'chunking',
    fileName: file.name,
    message:
      chunkingStrategy === 'semantic'
        ? `Running structure-aware semantic chunker (max ${chunkSize} chars, overlap ${chunkOverlap})…`
        : `Running fixed-size sliding chunker (${chunkSize} chars, overlap ${chunkOverlap})…`,
    totalPages: parsed.pages.length,
    currentPage: parsed.pages.length,
    chunkCount: 0,
    elapsedMs: elapsed(),
    throughputChunksPerSec: 0,
  });

  const draftChunks = await runChunker(
    parsed.pages,
    {
      documentId: docId,
      strategy: chunkingStrategy,
      chunkSize,
      chunkOverlap,
      semanticDropThreshold,
    },
    chunkingStrategy === 'semantic'
      ? async (segmentTexts) => {
          const res = await routeEmbedTexts(segmentTexts, {
            batchSize: 16,
            concurrency: 2,
            purpose: 'index',
            signal,
          });
          return res.embeddings;
        }
      : undefined
  );

  if (draftChunks.length === 0) {
    throw new Error(`Chunking produced zero chunks for "${file.name}".`);
  }

  // Stage 4: Generating Embeddings (batched with concurrency limits)
  const batchSize = 12;
  const totalBatches = Math.ceil(draftChunks.length / batchSize);
  onProgress({
    stage: 'embedding',
    fileName: file.name,
    message: `Generating Gemini embeddings (batch 0/${totalBatches})…`,
    chunkCount: draftChunks.length,
    currentBatch: 0,
    totalBatches,
    elapsedMs: elapsed(),
    throughputChunksPerSec: calcThroughput(draftChunks.length, elapsed()),
  });

  const existingDocs = await repository.listDocuments();
  const { embeddings } = await routeEmbedTexts(
    draftChunks.map((c) => `${c.sectionHeader ? `[${c.sectionHeader}]\n` : ''}${c.content}`),
    {
      batchSize,
      concurrency: 2,
      purpose: 'index',
      corpusHasDocuments: existingDocs.length > 0,
      signal,
      onBatchComplete: (completedBatches, total) => {
        onProgress({
          stage: 'embedding',
          fileName: file.name,
          message: `Generating embeddings (batch ${completedBatches}/${total})…`,
          chunkCount: draftChunks.length,
          currentBatch: completedBatches,
          totalBatches: total,
          elapsedMs: elapsed(),
          throughputChunksPerSec: calcThroughput(
            Math.min(draftChunks.length, completedBatches * batchSize),
            elapsed()
          ),
        });
      },
    }
  );

  // Stage 5: Indexing to DB
  onProgress({
    stage: 'indexing',
    fileName: file.name,
    message: `Persisting ${draftChunks.length} vectors and metadata to database…`,
    chunkCount: draftChunks.length,
    currentBatch: totalBatches,
    totalBatches,
    elapsedMs: elapsed(),
    throughputChunksPerSec: calcThroughput(draftChunks.length, elapsed()),
  });

  const now = new Date().toISOString();
  const chunks: Chunk[] = draftChunks.map((draft, idx) => ({
    ...draft,
    embedding: embeddings[idx] ?? [],
    createdAt: now,
  }));

  const totalTokens = chunks.reduce((sum, c) => sum + c.tokenCount, 0);

  const document: Document = {
    id: docId,
    title: parsed.title,
    fileName: file.name,
    sourceType: parsed.sourceType,
    contentHash,
    byteSize: rawBuffer.byteLength,
    pageCount: parsed.pages.length,
    chunkCount: chunks.length,
    totalTokens,
    chunkingStrategy,
    chunkSize,
    chunkOverlap,
    rawPages: parsed.pages,
    createdAt: now,
    updatedAt: now,
  };

  await repository.saveDocumentWithChunks(document, chunks);

  onProgress({
    stage: 'complete',
    fileName: file.name,
    message: `Indexed ${chunks.length} chunks (${totalTokens.toLocaleString()} tokens) in ${elapsed()}ms.`,
    chunkCount: chunks.length,
    currentBatch: totalBatches,
    totalBatches,
    elapsedMs: elapsed(),
    throughputChunksPerSec: calcThroughput(chunks.length, elapsed()),
    documentId: document.id,
  });

  return {
    document,
    chunks,
    deduplicated: false,
  };
}

export interface ReindexDocumentParams {
  document: Document;
  repository: IRagRepository;
  chunkingStrategy: ChunkingStrategy;
  chunkSize: number;
  chunkOverlap: number;
  semanticDropThreshold?: number;
  allowEmbeddingRelock?: boolean;
  onProgress: (event: IngestionProgressEvent) => void;
  signal?: AbortSignal;
}

export async function reindexDocumentPipeline(
  params: ReindexDocumentParams
): Promise<{ document: Document; chunks: Chunk[] }> {
  const {
    document,
    repository,
    chunkingStrategy,
    chunkSize,
    chunkOverlap,
    semanticDropThreshold = 0.72,
    allowEmbeddingRelock = false,
    onProgress,
    signal,
  } = params;

  const startMs = performance.now();
  const elapsed = () => Math.round(performance.now() - startMs);

  onProgress({
    stage: 'chunking',
    fileName: document.fileName,
    message: `Re-chunking "${document.title}" with ${chunkingStrategy} strategy (${chunkSize}/${chunkOverlap})…`,
    chunkCount: 0,
    elapsedMs: elapsed(),
    throughputChunksPerSec: 0,
  });

  const draftChunks = await runChunker(
    document.rawPages,
    {
      documentId: document.id,
      strategy: chunkingStrategy,
      chunkSize,
      chunkOverlap,
      semanticDropThreshold,
    },
    chunkingStrategy === 'semantic'
      ? async (segmentTexts) => {
          const res = await routeEmbedTexts(segmentTexts, {
            batchSize: 16,
            concurrency: 2,
            purpose: 'index',
            allowRelock: allowEmbeddingRelock,
            signal,
          });
          return res.embeddings;
        }
      : undefined
  );

  const batchSize = 12;
  const totalBatches = Math.ceil(draftChunks.length / batchSize);

  onProgress({
    stage: 'embedding',
    fileName: document.fileName,
    message: `Embedding ${draftChunks.length} re-indexed chunks (batch 0/${totalBatches})…`,
    chunkCount: draftChunks.length,
    currentBatch: 0,
    totalBatches,
    elapsedMs: elapsed(),
    throughputChunksPerSec: 0,
  });

  const { embeddings } = await routeEmbedTexts(
    draftChunks.map((c) => `${c.sectionHeader ? `[${c.sectionHeader}]\n` : ''}${c.content}`),
    {
      batchSize,
      concurrency: 2,
      purpose: 'index',
      allowRelock: allowEmbeddingRelock,
      corpusHasDocuments: !allowEmbeddingRelock,
      signal,
      onBatchComplete: (completedBatches, total) => {
        onProgress({
          stage: 'embedding',
          fileName: document.fileName,
          message: `Embedding ${draftChunks.length} re-indexed chunks (batch ${completedBatches}/${total})…`,
          chunkCount: draftChunks.length,
          currentBatch: completedBatches,
          totalBatches: total,
          elapsedMs: elapsed(),
          throughputChunksPerSec: calcThroughput(
            Math.min(draftChunks.length, completedBatches * batchSize),
            elapsed()
          ),
        });
      },
    }
  );

  onProgress({
    stage: 'indexing',
    fileName: document.fileName,
    message: `Replacing ${draftChunks.length} chunks in database…`,
    chunkCount: draftChunks.length,
    currentBatch: totalBatches,
    totalBatches,
    elapsedMs: elapsed(),
    throughputChunksPerSec: calcThroughput(draftChunks.length, elapsed()),
  });

  const now = new Date().toISOString();
  const chunks: Chunk[] = draftChunks.map((draft, idx) => ({
    ...draft,
    embedding: embeddings[idx] ?? [],
    createdAt: now,
  }));

  const totalTokens = chunks.reduce((sum, c) => sum + c.tokenCount, 0);
  const updatedDoc: Document = {
    ...document,
    chunkCount: chunks.length,
    totalTokens,
    chunkingStrategy,
    chunkSize,
    chunkOverlap,
    updatedAt: now,
  };

  await repository.replaceDocumentChunks(updatedDoc, chunks);

  onProgress({
    stage: 'complete',
    fileName: document.fileName,
    message: `Re-indexed ${chunks.length} chunks under ${chunkingStrategy} strategy in ${elapsed()}ms.`,
    chunkCount: chunks.length,
    currentBatch: totalBatches,
    totalBatches,
    elapsedMs: elapsed(),
    throughputChunksPerSec: calcThroughput(chunks.length, elapsed()),
    documentId: updatedDoc.id,
  });

  return { document: updatedDoc, chunks };
}
