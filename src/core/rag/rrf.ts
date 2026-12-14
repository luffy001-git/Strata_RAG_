import type { Chunk, RetrievalMode, RetrievedChunk } from '../../domain/schemas';
import { searchBm25, type Bm25Match } from './bm25';
import { TopKMinHeap } from './structures';
import { searchDenseCosine, type DenseMatch } from './vector';

export interface HybridRetrievalInput {
  query: string;
  queryEmbedding: number[];
  chunks: Chunk[];
  documentTitles: Map<string, string>;
  mode: RetrievalMode;
  topK: number;
  rrfK?: number;
}

export interface ChunkLookupRecord {
  id: string;
  documentId: string;
  chunkIndex: number;
  pageNumber: number;
  sectionHeader: string;
  content: string;
  tokenCount: number;
}

export function fusePreRankedMatches(params: {
  denseMatches: DenseMatch[];
  sparseMatches: Bm25Match[];
  chunkById: ReadonlyMap<string, ChunkLookupRecord>;
  documentTitles: ReadonlyMap<string, string>;
  mode: RetrievalMode;
  topK: number;
  rrfK?: number;
}): RetrievedChunk[] {
  const { denseMatches, sparseMatches, chunkById, documentTitles, mode, topK, rrfK = 60 } = params;
  if (topK <= 0 || (denseMatches.length === 0 && sparseMatches.length === 0)) {
    return [];
  }

  const denseMap = new Map<string, DenseMatch>();
  for (let i = 0; i < denseMatches.length; i++) {
    denseMap.set(denseMatches[i].id, denseMatches[i]);
  }

  const sparseMap = new Map<string, Bm25Match>();
  let maxBm25 = 1e-6;
  for (let i = 0; i < sparseMatches.length; i++) {
    const m = sparseMatches[i];
    sparseMap.set(m.id, m);
    if (m.score > maxBm25) maxBm25 = m.score;
  }

  const candidateIds = new Set<string>();
  for (let i = 0; i < denseMatches.length; i++) candidateIds.add(denseMatches[i].id);
  for (let i = 0; i < sparseMatches.length; i++) candidateIds.add(sparseMatches[i].id);

  interface CombinedEntry {
    chunk: ChunkLookupRecord;
    cosineScore: number | null;
    bm25Score: number | null;
    rrfScore: number;
    denseRank: number | null;
    sparseRank: number | null;
    sortKey: number;
    effectiveScore: number;
  }

  // O(C log K) top-K extraction with O(K) heap space
  const heap = new TopKMinHeap<CombinedEntry>(topK, (entry) => entry.sortKey);
  const bm25Denom = Math.max(maxBm25, 4.5);

  for (const id of candidateIds) {
    const chunk = chunkById.get(id);
    if (!chunk) continue;

    const dense = denseMap.get(id);
    const sparse = sparseMap.get(id);

    const rrfScore =
      (dense ? 1 / (rrfK + dense.rank) : 0) + (sparse ? 1 / (rrfK + sparse.rank) : 0);

    const normalizedBm25 = sparse ? Math.min(1, sparse.score / bm25Denom) : 0;
    const cosineVal = dense ? Math.max(0, Math.min(1, dense.score)) : 0;

    let sortKey = rrfScore;
    let effectiveScore = cosineVal;

    if (mode === 'dense') {
      sortKey = dense?.score ?? -1;
      effectiveScore = cosineVal;
    } else if (mode === 'bm25') {
      sortKey = sparse?.score ?? 0;
      effectiveScore = normalizedBm25;
    } else {
      sortKey = rrfScore;
      effectiveScore =
        dense && sparse
          ? Math.min(1, cosineVal * 0.78 + normalizedBm25 * 0.22)
          : dense
            ? cosineVal
            : normalizedBm25 * 0.85;
    }

    if (heap.size < topK || sortKey > heap.peekScore()) {
      heap.push({
        chunk,
        cosineScore: dense ? dense.score : null,
        bm25Score: sparse ? sparse.score : null,
        rrfScore: Number(rrfScore.toFixed(6)),
        denseRank: dense ? dense.rank : null,
        sparseRank: sparse ? sparse.rank : null,
        sortKey,
        effectiveScore: Number(effectiveScore.toFixed(4)),
      });
    }
  }

  return heap.toSortedDescending().map((entry, idx) => ({
    chunkId: entry.chunk.id,
    documentId: entry.chunk.documentId,
    documentTitle: documentTitles.get(entry.chunk.documentId) ?? 'Untitled Document',
    chunkIndex: entry.chunk.chunkIndex,
    citationIndex: idx + 1,
    pageNumber: entry.chunk.pageNumber,
    sectionHeader: entry.chunk.sectionHeader,
    content: entry.chunk.content,
    tokenCount: entry.chunk.tokenCount,
    cosineScore: entry.cosineScore,
    bm25Score: entry.bm25Score,
    rrfScore: entry.rrfScore,
    rerankScore: null,
    rerankRationale: null,
    denseRank: entry.denseRank,
    sparseRank: entry.sparseRank,
    effectiveScore: entry.effectiveScore,
  }));
}

export function fuseReciprocalRank(input: HybridRetrievalInput): RetrievedChunk[] {
  const { query, queryEmbedding, chunks, documentTitles, mode, topK, rrfK = 60 } = input;
  if (chunks.length === 0 || topK <= 0) return [];

  const candidateLimit = Math.max(topK * 4, 30);

  const denseMatches =
    mode === 'dense' || mode === 'hybrid'
      ? searchDenseCosine(
          queryEmbedding,
          chunks.map((c) => ({ id: c.id, embedding: c.embedding })),
          candidateLimit
        )
      : [];

  const sparseMatches =
    mode === 'bm25' || mode === 'hybrid'
      ? searchBm25(
          query,
          chunks.map((c) => ({
            id: c.id,
            text: c.content,
            sectionHeader: c.sectionHeader,
          })),
          candidateLimit
        )
      : [];

  const chunkById = new Map<string, ChunkLookupRecord>();
  for (let i = 0; i < chunks.length; i++) {
    chunkById.set(chunks[i].id, chunks[i]);
  }

  return fusePreRankedMatches({
    denseMatches,
    sparseMatches,
    chunkById,
    documentTitles,
    mode,
    topK,
    rrfK,
  });
}
