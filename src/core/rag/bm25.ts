import { TopKMinHeap } from './structures';

export interface SparseSearchCandidate {
  id: string;
  text: string;
  sectionHeader?: string;
  documentId?: string;
}

export interface Bm25Match {
  id: string;
  score: number;
  rank: number;
}

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'but', 'by', 'for', 'from',
  'has', 'have', 'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the',
  'this', 'to', 'was', 'were', 'will', 'with', 'what', 'when', 'where',
  'which', 'who', 'why', 'how', 'does', 'do', 'can', 'could', 'would', 'should',
]);

const TOKEN_SCAN_REGEX = /[a-z0-9_.-]+/g;

/**
 * Single-pass zero-intermediate-string tokenizer.
 * Replaces multi-pass replace/split/map/filter pipeline with one streaming regex scan.
 */
export function tokenizeForBm25(text: string): string[] {
  const lower = text.toLowerCase();
  const tokens: string[] = [];
  TOKEN_SCAN_REGEX.lastIndex = 0;

  let match: RegExpExecArray | null = TOKEN_SCAN_REGEX.exec(lower);
  while (match !== null) {
    let raw = match[0];
    let start = 0;
    let end = raw.length;
    while (start < end && (raw.charCodeAt(start) === 46 || raw.charCodeAt(start) === 95 || raw.charCodeAt(start) === 45)) {
      start += 1;
    }
    while (end > start && (raw.charCodeAt(end - 1) === 46 || raw.charCodeAt(end - 1) === 95 || raw.charCodeAt(end - 1) === 45)) {
      end -= 1;
    }
    if (end - start > 1) {
      raw = start === 0 && end === raw.length ? raw : raw.slice(start, end);
      if (!STOPWORDS.has(raw)) {
        tokens.push(raw);
      }
    }
    match = TOKEN_SCAN_REGEX.exec(lower);
  }

  return tokens;
}

interface CompressedPostings {
  docIndices: Uint32Array;
  termFreqs: Uint16Array;
}

/**
 * Compressed TypedArray Inverted Index for Okapi BM25.
 *
 * Complexity:
 * - Build: O(N * L) once on corpus ingestion/change.
 * - Space: Compact Uint32Array docIds + Uint16Array TFs (~75% smaller than per-doc Map<string, number>).
 * - Query: O(sum_{t in Q} df(t) + M log K) time and O(M + K) space, visiting ONLY matching postings
 *          instead of re-tokenizing and scanning all N documents on every query.
 */
export class InvertedBm25Index {
  readonly docCount: number;
  readonly avgDocLen: number;
  private readonly ids: string[];
  private readonly docIds: string[];
  private readonly docLengths: Uint16Array;
  private readonly postings = new Map<string, CompressedPostings>();
  // Reusable scratch buffers eliminate per-query Float32Array/Uint32Array GC allocations
  private readonly scoreScratch: Float32Array;
  private readonly touchedDocs: Uint32Array;
  private readonly touchedStamp: Uint32Array;
  private queryEpoch = 0;

  constructor(candidates: SparseSearchCandidate[]) {
    this.docCount = candidates.length;
    this.ids = new Array(this.docCount);
    this.docIds = new Array(this.docCount);
    this.docLengths = new Uint16Array(this.docCount);
    this.scoreScratch = new Float32Array(this.docCount);
    this.touchedDocs = new Uint32Array(this.docCount);
    this.touchedStamp = new Uint32Array(this.docCount);

    const tempPostings = new Map<string, { docs: number[]; freqs: number[] }>();
    const docTf = new Map<string, number>();
    let totalLen = 0;

    for (let docIdx = 0; docIdx < this.docCount; docIdx++) {
      const c = candidates[docIdx];
      this.ids[docIdx] = c.id;
      this.docIds[docIdx] = c.documentId ?? '';

      docTf.clear();
      let len = 0;

      if (c.sectionHeader) {
        const headerTokens = tokenizeForBm25(c.sectionHeader);
        for (let i = 0; i < headerTokens.length; i++) {
          const t = headerTokens[i];
          // Boost section header tokens 2x to mirror PostgreSQL setweight(A/B)
          docTf.set(t, (docTf.get(t) ?? 0) + 2);
          len += 2;
        }
      }

      const bodyTokens = tokenizeForBm25(c.text);
      for (let i = 0; i < bodyTokens.length; i++) {
        const t = bodyTokens[i];
        docTf.set(t, (docTf.get(t) ?? 0) + 1);
        len += 1;
      }

      this.docLengths[docIdx] = Math.min(65535, len);
      totalLen += len;

      for (const [term, freq] of docTf) {
        let bucket = tempPostings.get(term);
        if (!bucket) {
          bucket = { docs: [], freqs: [] };
          tempPostings.set(term, bucket);
        }
        bucket.docs.push(docIdx);
        bucket.freqs.push(Math.min(65535, freq));
      }
    }

    this.avgDocLen = totalLen / Math.max(1, this.docCount);

    // Freeze into cache-friendly TypedArrays
    for (const [term, bucket] of tempPostings) {
      this.postings.set(term, {
        docIndices: Uint32Array.from(bucket.docs),
        termFreqs: Uint16Array.from(bucket.freqs),
      });
    }
  }

  get vocabularySize(): number {
    return this.postings.size;
  }

  get byteLength(): number {
    let bytes = this.docLengths.byteLength;
    for (const p of this.postings.values()) {
      bytes += p.docIndices.byteLength + p.termFreqs.byteLength;
    }
    return bytes;
  }

  search(
    query: string,
    topK: number,
    options: {
      allowedDocIds?: ReadonlySet<string> | null;
      k1?: number;
      b?: number;
    } = {}
  ): Bm25Match[] {
    if (this.docCount === 0 || topK <= 0) return [];

    const queryTerms = Array.from(new Set(tokenizeForBm25(query)));
    if (queryTerms.length === 0) return [];

    const k1 = options.k1 ?? 1.5;
    const b = options.b ?? 0.75;
    const allowedDocIds = options.allowedDocIds;
    const filterActive = Boolean(allowedDocIds && allowedDocIds.size > 0);

    // Advance epoch stamp so we clear touched scores in O(M) instead of O(N)
    this.queryEpoch += 1;
    if (this.queryEpoch >= 0xffffffff) {
      this.touchedStamp.fill(0);
      this.queryEpoch = 1;
    }
    const epoch = this.queryEpoch;

    // Effective N & avgDocLen when filtering by document subset
    let effectiveN = this.docCount;
    let effectiveAvgLen = this.avgDocLen;
    if (filterActive) {
      let subsetCount = 0;
      let subsetLen = 0;
      for (let i = 0; i < this.docCount; i++) {
        if (allowedDocIds!.has(this.docIds[i])) {
          subsetCount += 1;
          subsetLen += this.docLengths[i];
        }
      }
      if (subsetCount === 0) return [];
      effectiveN = subsetCount;
      effectiveAvgLen = subsetLen / subsetCount;
    }

    const safeAvgLen = Math.max(1, effectiveAvgLen);
    let touchedCount = 0;

    for (let tIdx = 0; tIdx < queryTerms.length; tIdx++) {
      const posting = this.postings.get(queryTerms[tIdx]);
      if (!posting) continue;

      const { docIndices, termFreqs } = posting;
      const postingLen = docIndices.length;

      let df = postingLen;
      if (filterActive) {
        df = 0;
        for (let i = 0; i < postingLen; i++) {
          if (allowedDocIds!.has(this.docIds[docIndices[i]])) {
            df += 1;
          }
        }
        if (df === 0) continue;
      }

      // Robertson-Sparck Jones IDF with +1 smoothing to avoid negative IDF on small corpora
      const idf = Math.log(1 + (effectiveN - df + 0.5) / (df + 0.5));
      const idfScale = idf * (k1 + 1);

      for (let i = 0; i < postingLen; i++) {
        const docIdx = docIndices[i];
        if (filterActive && !allowedDocIds!.has(this.docIds[docIdx])) continue;

        const tf = termFreqs[i];
        const denom = tf + k1 * (1 - b + (b * this.docLengths[docIdx]) / safeAvgLen);
        const contrib = (idfScale * tf) / denom;

        if (this.touchedStamp[docIdx] !== epoch) {
          this.touchedStamp[docIdx] = epoch;
          this.scoreScratch[docIdx] = contrib;
          this.touchedDocs[touchedCount] = docIdx;
          touchedCount += 1;
        } else {
          this.scoreScratch[docIdx] += contrib;
        }
      }
    }

    if (touchedCount === 0) return [];

    // O(M log K) top-K extraction with O(K) auxiliary space
    const heap = new TopKMinHeap<{ docIdx: number; score: number }>(topK, (item) => item.score);
    for (let i = 0; i < touchedCount; i++) {
      const docIdx = this.touchedDocs[i];
      const score = this.scoreScratch[docIdx];
      if (score > 0 && (heap.size < topK || score > heap.peekScore())) {
        heap.push({ docIdx, score });
      }
    }

    return heap.toSortedDescending().map((item, idx) => ({
      id: this.ids[item.docIdx],
      score: Number(item.score.toFixed(6)),
      rank: idx + 1,
    }));
  }
}

export function searchBm25(
  query: string,
  candidates: SparseSearchCandidate[],
  topK: number,
  k1 = 1.5,
  b = 0.75
): Bm25Match[] {
  if (candidates.length === 0 || topK <= 0) return [];
  const index = new InvertedBm25Index(candidates);
  return index.search(query, topK, { k1, b });
}
