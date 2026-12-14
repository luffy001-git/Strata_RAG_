import type { Chunk, RetrievalMode, RetrievedChunk } from '../../domain/schemas';
import { InvertedBm25Index } from './bm25';
import { fusePreRankedMatches, type ChunkLookupRecord } from './rrf';
import { ContiguousVectorMatrix } from './vector';

export interface IndexedSearchRequest {
  query: string;
  queryEmbedding: ArrayLike<number>;
  documentIds: string[];
  mode: RetrievalMode;
  topK: number;
  rrfK?: number;
}

/**
 * Unified in-memory hybrid search index combining:
 * 1) ContiguousVectorMatrix (pre-normalized Float32Array, 4B/dim, unrolled dot product, O(N log K))
 * 2) InvertedBm25Index (compressed Uint32Array/Uint16Array postings, O(sum df(t) + M log K))
 * 3) Lean ChunkLookupRecord map (drops boxed JS number[] embeddings to cut RAM by >50%)
 */
export class CorpusSearchIndex {
  private readonly vectorMatrix: ContiguousVectorMatrix;
  private readonly bm25Index: InvertedBm25Index;
  private readonly chunkById = new Map<string, ChunkLookupRecord>();
  private readonly documentTitles: Map<string, string>;

  constructor(chunks: Chunk[], documentTitles: Map<string, string>) {
    this.documentTitles = new Map(documentTitles);

    const vectorInputs = new Array<{ id: string; documentId: string; embedding: number[] }>(chunks.length);
    const sparseInputs = new Array<{
      id: string;
      text: string;
      sectionHeader: string;
      documentId: string;
    }>(chunks.length);

    for (let i = 0; i < chunks.length; i++) {
      const c = chunks[i];
      vectorInputs[i] = { id: c.id, documentId: c.documentId, embedding: c.embedding };
      sparseInputs[i] = {
        id: c.id,
        text: c.content,
        sectionHeader: c.sectionHeader,
        documentId: c.documentId,
      };
      // Store metadata without boxed JS number[] embedding to avoid duplicate memory
      this.chunkById.set(c.id, {
        id: c.id,
        documentId: c.documentId,
        chunkIndex: c.chunkIndex,
        pageNumber: c.pageNumber,
        sectionHeader: c.sectionHeader,
        content: c.content,
        tokenCount: c.tokenCount,
      });
    }

    this.vectorMatrix = new ContiguousVectorMatrix(vectorInputs);
    this.bm25Index = new InvertedBm25Index(sparseInputs);
  }

  get chunkCount(): number {
    return this.chunkById.size;
  }

  get indexByteSize(): number {
    return this.vectorMatrix.byteLength + this.bm25Index.byteLength;
  }

  search(req: IndexedSearchRequest): RetrievedChunk[] {
    const { query, queryEmbedding, documentIds, mode, topK, rrfK = 60 } = req;
    if (this.chunkById.size === 0 || topK <= 0) return [];

    const candidateLimit = Math.max(topK * 4, 30);
    const allowedDocIds =
      documentIds.length > 0 && documentIds.length < this.documentTitles.size
        ? new Set(documentIds)
        : documentIds.length > 0 && this.documentTitles.size === 0
          ? new Set(documentIds)
          : null;

    const denseMatches =
      mode === 'dense' || mode === 'hybrid'
        ? this.vectorMatrix.searchTopK(queryEmbedding, candidateLimit, allowedDocIds)
        : [];

    const sparseMatches =
      mode === 'bm25' || mode === 'hybrid'
        ? this.bm25Index.search(query, candidateLimit, { allowedDocIds })
        : [];

    return fusePreRankedMatches({
      denseMatches,
      sparseMatches,
      chunkById: this.chunkById,
      documentTitles: this.documentTitles,
      mode,
      topK,
      rrfK,
    });
  }
}
