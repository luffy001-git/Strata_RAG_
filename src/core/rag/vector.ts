import { TopKMinHeap } from './structures';

export function normalizeVectorToFloat32(vec: ArrayLike<number>): Float32Array {
  const len = vec.length;
  const out = new Float32Array(len);
  let normSq = 0;

  for (let i = 0; i < len; i++) {
    const v = vec[i];
    normSq += v * v;
  }

  if (normSq === 0) return out;
  const invNorm = 1 / Math.sqrt(normSq);

  for (let i = 0; i < len; i++) {
    out[i] = vec[i] * invNorm;
  }
  return out;
}

export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const len = a.length;
  if (len === 0 || b.length === 0 || len !== b.length) {
    return 0;
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < len; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }

  const denom = Math.sqrt(normA * normB);
  if (denom === 0) return 0;
  return dot / denom;
}

export interface DenseSearchCandidate {
  id: string;
  embedding: ArrayLike<number>;
}

export interface DenseMatch {
  id: string;
  score: number;
  rank: number;
}

/**
 * Unrolled dot product against a contiguous L2-normalized Float32Array slice.
 * Reduces per-candidate math from 3*D mul-adds + 2*sqrt down to 1*D mul-adds.
 */
function dotFloat32Offset(
  query: Float32Array,
  matrix: Float32Array,
  offset: number,
  dim: number
): number {
  let sum0 = 0;
  let sum1 = 0;
  let sum2 = 0;
  let sum3 = 0;
  let i = 0;
  const limit = dim - 3;

  for (; i < limit; i += 4) {
    const base = offset + i;
    sum0 += query[i] * matrix[base];
    sum1 += query[i + 1] * matrix[base + 1];
    sum2 += query[i + 2] * matrix[base + 2];
    sum3 += query[i + 3] * matrix[base + 3];
  }

  let total = sum0 + sum1 + sum2 + sum3;
  for (; i < dim; i++) {
    total += query[i] * matrix[offset + i];
  }
  return total;
}

/**
 * Space- & cache-optimized contiguous L2-normalized Float32Array vector matrix.
 * Space: 4 bytes/dim (50% reduction vs JS number[] + zero per-vector heap headers).
 * Query time: O(N * D / 4 + N log K) with O(K) auxiliary space via TopKMinHeap.
 */
export class ContiguousVectorMatrix {
  readonly count: number;
  readonly dim: number;
  private readonly ids: string[];
  private readonly docIds: string[];
  private readonly data: Float32Array;
  private readonly hasValidVector: Uint8Array;

  constructor(entries: Array<{ id: string; documentId: string; embedding: ArrayLike<number> }>) {
    this.count = entries.length;
    this.dim = entries.find((e) => e.embedding.length > 0)?.embedding.length ?? 0;
    this.ids = new Array(this.count);
    this.docIds = new Array(this.count);
    this.data = new Float32Array(this.count * this.dim);
    this.hasValidVector = new Uint8Array(this.count);

    for (let row = 0; row < this.count; row++) {
      const entry = entries[row];
      this.ids[row] = entry.id;
      this.docIds[row] = entry.documentId;

      if (this.dim === 0 || entry.embedding.length !== this.dim) {
        continue;
      }

      let normSq = 0;
      for (let j = 0; j < this.dim; j++) {
        const v = entry.embedding[j];
        normSq += v * v;
      }

      if (normSq === 0) continue;
      const invNorm = 1 / Math.sqrt(normSq);
      const offset = row * this.dim;
      for (let j = 0; j < this.dim; j++) {
        this.data[offset + j] = entry.embedding[j] * invNorm;
      }
      this.hasValidVector[row] = 1;
    }
  }

  get byteLength(): number {
    return this.data.byteLength + this.hasValidVector.byteLength;
  }

  searchTopK(
    queryEmbedding: ArrayLike<number>,
    topK: number,
    allowedDocIds?: ReadonlySet<string> | null
  ): DenseMatch[] {
    if (this.count === 0 || this.dim === 0 || queryEmbedding.length !== this.dim || topK <= 0) {
      return [];
    }

    const qNorm = normalizeVectorToFloat32(queryEmbedding);
    const heap = new TopKMinHeap<{ id: string; score: number }>(topK, (item) => item.score);
    const filterActive = Boolean(allowedDocIds && allowedDocIds.size > 0);

    for (let row = 0; row < this.count; row++) {
      if (this.hasValidVector[row] === 0) continue;
      if (filterActive && !allowedDocIds!.has(this.docIds[row])) continue;

      const score = dotFloat32Offset(qNorm, this.data, row * this.dim, this.dim);
      if (heap.size < topK || score > heap.peekScore()) {
        heap.push({ id: this.ids[row], score });
      }
    }

    return heap.toSortedDescending().map((item, idx) => ({
      id: item.id,
      score: Number(item.score.toFixed(6)),
      rank: idx + 1,
    }));
  }
}

export function searchDenseCosine(
  queryEmbedding: ArrayLike<number>,
  candidates: DenseSearchCandidate[],
  topK: number
): DenseMatch[] {
  const dim = queryEmbedding.length;
  if (dim === 0 || candidates.length === 0 || topK <= 0) {
    return [];
  }

  // Precompute query L2 norm once in O(D) instead of O(N * D)
  let queryNormSq = 0;
  for (let i = 0; i < dim; i++) {
    const q = queryEmbedding[i];
    queryNormSq += q * q;
  }
  if (queryNormSq === 0) return [];
  const queryNorm = Math.sqrt(queryNormSq);

  const heap = new TopKMinHeap<{ id: string; score: number }>(topK, (item) => item.score);

  for (let cIdx = 0; cIdx < candidates.length; cIdx++) {
    const c = candidates[cIdx];
    const emb = c.embedding;
    if (emb.length !== dim) continue;

    let dot = 0;
    let candNormSq = 0;
    for (let i = 0; i < dim; i++) {
      const v = emb[i];
      dot += queryEmbedding[i] * v;
      candNormSq += v * v;
    }

    const score = candNormSq > 0 ? dot / (queryNorm * Math.sqrt(candNormSq)) : 0;
    if (heap.size < topK || score > heap.peekScore()) {
      heap.push({ id: c.id, score });
    }
  }

  return heap.toSortedDescending().map((item, idx) => ({
    id: item.id,
    score: Number(item.score.toFixed(6)),
    rank: idx + 1,
  }));
}
