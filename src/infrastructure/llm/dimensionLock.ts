import type { EmbeddingDimensionLock, RoleAssignment } from './types';

export interface DimensionLockCheckResult {
  compatible: boolean;
  reason: string | null;
  locked: EmbeddingDimensionLock | null;
}

/**
 * Verifies whether a candidate embedding assignment and/or returned vector dimensionality
 * is compatible with the currently indexed corpus collection lock.
 *
 * Notice that Answer Generation and Reranker/Judge model switches NEVER touch this lock —
 * only Embedding provider/model/dimension changes are gated so dense/hybrid vector search
 * never fails with a dimension mismatch error.
 */
export function checkEmbeddingCompatibility(
  lock: EmbeddingDimensionLock | null,
  targetAssignment: RoleAssignment,
  observedDimensions?: number
): DimensionLockCheckResult {
  if (!lock) {
    return { compatible: true, reason: null, locked: null };
  }

  if (
    typeof observedDimensions === 'number' &&
    observedDimensions > 0 &&
    observedDimensions !== lock.dimensions
  ) {
    return {
      compatible: false,
      locked: lock,
      reason: `Vector dimension mismatch: corpus is locked to ${lock.dimensions}d (${lock.providerName} · ${lock.modelId}), but "${targetAssignment.modelId}" produced ${observedDimensions}d vectors. Re-index your corpus or revert to the locked embedding model.`,
    };
  }

  if (
    lock.providerId !== targetAssignment.providerId ||
    lock.modelId !== targetAssignment.modelId
  ) {
    return {
      compatible: false,
      locked: lock,
      reason: `Embedding space mismatch: indexed documents are locked to ${lock.providerName} · ${lock.modelId} (${lock.dimensions}d). Switching embedding models to "${targetAssignment.modelId}" requires re-indexing the corpus so cosine similarity remains valid.`,
    };
  }

  return { compatible: true, reason: null, locked: lock };
}

export function createEmbeddingLock(params: {
  providerId: string;
  providerName: string;
  modelId: string;
  dimensions: number;
}): EmbeddingDimensionLock {
  return {
    providerId: params.providerId,
    providerName: params.providerName,
    modelId: params.modelId,
    dimensions: params.dimensions,
    lockedAt: new Date().toISOString(),
  };
}
