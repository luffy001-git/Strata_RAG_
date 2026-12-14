/**
 * Pure utilities for speculative parallel rerank + generation pipelines.
 * Ensures 100% citation and ranking exactness when overlapping reranking with streaming generation.
 */

export function buildCitationPermutation(
  speculativeChunkIds: readonly string[],
  rerankedChunkIds: readonly string[]
): Map<number, number> | null {
  if (speculativeChunkIds.length !== rerankedChunkIds.length || speculativeChunkIds.length === 0) {
    return null;
  }

  const newIndexById = new Map<string, number>();
  for (let i = 0; i < rerankedChunkIds.length; i++) {
    newIndexById.set(rerankedChunkIds[i], i + 1);
  }

  const permutation = new Map<number, number>();
  for (let i = 0; i < speculativeChunkIds.length; i++) {
    const newIndex = newIndexById.get(speculativeChunkIds[i]);
    if (newIndex === undefined) {
      // A chunk outside the speculative set entered Top-K -> speculative miss
      return null;
    }
    permutation.set(i + 1, newIndex);
  }

  return permutation;
}

export function isIdentityPermutation(permutation: ReadonlyMap<number, number>): boolean {
  for (const [oldIdx, newIdx] of permutation) {
    if (oldIdx !== newIdx) return false;
  }
  return true;
}

const COMPLETE_CITATION_RE = /\[(\d+)\]/g;
const TRAILING_PARTIAL_CITATION_RE = /\[\d{0,2}$/;

/**
 * Streaming citation index remapper that safely handles `[N]` tokens split across
 * arbitrary SSE chunk boundaries (e.g. `"[1"` + `"]"`).
 * Zero-overhead fast path when permutation is identity.
 */
export class StreamingCitationRemapper {
  private readonly permutation: ReadonlyMap<number, number>;
  private readonly identity: boolean;
  private carry = '';

  constructor(permutation: ReadonlyMap<number, number>) {
    this.permutation = permutation;
    this.identity = isIdentityPermutation(permutation);
  }

  push(delta: string): string {
    if (!delta) return '';
    if (this.identity) return delta;

    const combined = this.carry + delta;
    const partialMatch = TRAILING_PARTIAL_CITATION_RE.exec(combined);
    let safePart = combined;
    if (partialMatch) {
      safePart = combined.slice(0, partialMatch.index);
      this.carry = partialMatch[0];
    } else {
      this.carry = '';
    }

    if (!safePart) return '';
    return this.remapComplete(safePart);
  }

  flush(): string {
    if (this.identity || !this.carry) return '';
    const remaining = this.carry;
    this.carry = '';
    return this.remapComplete(remaining);
  }

  private remapComplete(text: string): string {
    return text.replace(COMPLETE_CITATION_RE, (full, digits: string) => {
      const oldIdx = Number.parseInt(digits, 10);
      const mapped = this.permutation.get(oldIdx);
      return mapped !== undefined ? `[${mapped}]` : full;
    });
  }
}

/**
 * Builds a partial 1-based citation map from a speculative superset (e.g. fetchK=7)
 * onto the final reranked Top-K subset (e.g. topK=5). Any dropped tail chunk is omitted.
 */
export function buildSubsetCitationMap(
  speculativeChunkIds: readonly string[],
  rerankedChunkIds: readonly string[]
): Map<number, number> {
  const newIndexById = new Map<string, number>();
  for (let i = 0; i < rerankedChunkIds.length; i++) {
    newIndexById.set(rerankedChunkIds[i], i + 1);
  }
  const subsetMap = new Map<number, number>();
  for (let i = 0; i < speculativeChunkIds.length; i++) {
    const newIndex = newIndexById.get(speculativeChunkIds[i]);
    if (newIndex !== undefined) {
      subsetMap.set(i + 1, newIndex);
    }
  }
  return subsetMap;
}

/**
 * Validates and remaps every inline citation `[N]` in a completed speculative superset answer.
 * Returns the remapped answer if and only if every cited chunk belongs to reranked Top-K;
 * returns `null` if the answer is empty or cites a dropped tail chunk.
 */
export function remapAndValidateSupersetAnswer(
  text: string,
  subsetMap: ReadonlyMap<number, number>
): string | null {
  if (!text.trim()) return null;
  let allValid = true;
  const remapped = text.replace(COMPLETE_CITATION_RE, (full, digits: string) => {
    const oldIdx = Number.parseInt(digits, 10);
    const mapped = subsetMap.get(oldIdx);
    if (mapped === undefined) {
      allValid = false;
      return full;
    }
    return `[${mapped}]`;
  });
  return allValid ? remapped : null;
}

