import type {
  Document,
  EvalCase,
  EvalResult,
  EvalSummaryMetrics,
  RetrievedChunk,
  StrategyConfig,
} from '../../domain/schemas';

export function findDocumentsNeedingReindex(
  documents: ReadonlyArray<
    Pick<Document, 'id' | 'title' | 'chunkingStrategy' | 'chunkSize' | 'chunkOverlap' | 'rawPages'>
  >,
  strategy: Pick<StrategyConfig, 'chunkingStrategy' | 'chunkSize' | 'chunkOverlap'>,
  options?: { matchSizeAndOverlap?: boolean }
): Array<
  Pick<Document, 'id' | 'title' | 'chunkingStrategy' | 'chunkSize' | 'chunkOverlap' | 'rawPages'>
> {
  const matchSizeAndOverlap = options?.matchSizeAndOverlap ?? true;
  return documents.filter((doc) => {
    if (!doc.rawPages || doc.rawPages.length === 0) return false;
    if (doc.chunkingStrategy !== strategy.chunkingStrategy) return true;
    if (
      matchSizeAndOverlap &&
      (doc.chunkSize !== strategy.chunkSize || doc.chunkOverlap !== strategy.chunkOverlap)
    ) {
      return true;
    }
    return false;
  });
}

function normalizeForMatch(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function chunkMatchesGroundTruth(
  chunk: Pick<RetrievedChunk, 'content' | 'pageNumber'>,
  evalCase: Pick<EvalCase, 'ground_truth_snippet' | 'expected_page'>
): boolean {
  const snippetNorm = normalizeForMatch(evalCase.ground_truth_snippet);
  const chunkNorm = normalizeForMatch(chunk.content);

  if (snippetNorm.length >= 12) {
    if (chunkNorm.includes(snippetNorm)) {
      return true;
    }
    // Fuzzy token recall (>= 70% of ground-truth snippet significant terms appear in the chunk)
    const snippetTokens = snippetNorm.split(' ').filter((t) => t.length > 2);
    if (snippetTokens.length > 0) {
      const chunkTokenSet = new Set(chunkNorm.split(' '));
      let hits = 0;
      for (const token of snippetTokens) {
        if (chunkTokenSet.has(token)) hits += 1;
      }
      if (hits / snippetTokens.length >= 0.7) {
        return true;
      }
    }
  }

  if (evalCase.expected_page !== null && evalCase.expected_page !== undefined) {
    if (chunk.pageNumber === evalCase.expected_page && snippetNorm.length < 12) {
      return true;
    }
  }

  return false;
}

export function computeRetrievalHitAndMrr(
  retrievedChunks: Array<Pick<RetrievedChunk, 'content' | 'pageNumber'>>,
  evalCase: Pick<EvalCase, 'ground_truth_snippet' | 'expected_page' | 'is_unanswerable'>
): { hitAtK: boolean; reciprocalRank: number } {
  if (evalCase.is_unanswerable) {
    return { hitAtK: false, reciprocalRank: 0 };
  }

  for (let i = 0; i < retrievedChunks.length; i++) {
    if (chunkMatchesGroundTruth(retrievedChunks[i], evalCase)) {
      return {
        hitAtK: true,
        reciprocalRank: Number((1 / (i + 1)).toFixed(4)),
      };
    }
  }

  return { hitAtK: false, reciprocalRank: 0 };
}

export function computePercentile(values: number[], percentile: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = (percentile / 100) * (sorted.length - 1);
  const lower = Math.floor(rank);
  const upper = Math.ceil(rank);
  if (lower === upper) return Math.round(sorted[lower]);
  const weight = rank - lower;
  return Math.round(sorted[lower] * (1 - weight) + sorted[upper] * weight);
}

export function computeEmptySummary(totalCases = 0): EvalSummaryMetrics {
  return {
    totalCases,
    completedCases: 0,
    answerableCases: 0,
    unanswerableCases: 0,
    hitRateAtK: 0,
    mrr: 0,
    avgGroundedness: 0,
    avgCitationAccuracy: 0,
    abstentionAccuracy: 0,
    latencyP50Ms: 0,
    latencyP95Ms: 0,
    totalTokens: 0,
    totalCostUsd: 0,
    retrievalMissCount: 0,
    hallucinatedCitationCount: 0,
  };
}

export function summarizeEvalResults(
  results: EvalResult[],
  totalPlannedCases: number
): EvalSummaryMetrics {
  if (results.length === 0) {
    return computeEmptySummary(totalPlannedCases);
  }

  const answerable = results.filter((r) => !r.isUnanswerable);
  const unanswerable = results.filter((r) => r.isUnanswerable);

  const hitCount = answerable.filter((r) => r.hitAtK).length;
  const hitRateAtK = answerable.length > 0 ? hitCount / answerable.length : 0;

  const mrrSum = answerable.reduce((acc, r) => acc + r.reciprocalRank, 0);
  const mrr = answerable.length > 0 ? mrrSum / answerable.length : 0;

  const avgGroundedness =
    results.reduce((acc, r) => acc + r.groundednessScore, 0) / results.length;

  const avgCitationAccuracy =
    results.reduce((acc, r) => acc + r.citationAccuracyScore, 0) / results.length;

  const abstentionCorrectCount = results.filter((r) => r.abstentionCorrect).length;
  const abstentionAccuracy = abstentionCorrectCount / results.length;

  const latencies = results.map((r) => r.latencyMs);
  const latencyP50Ms = computePercentile(latencies, 50);
  const latencyP95Ms = computePercentile(latencies, 95);

  const totalTokens = results.reduce((acc, r) => acc + r.totalTokens, 0);
  const totalCostUsd = Number(
    results.reduce((acc, r) => acc + r.estimatedCostUsd, 0).toFixed(6)
  );

  const retrievalMissCount = answerable.filter((r) => !r.hitAtK).length;
  const hallucinatedCitationCount = results.filter((r) => r.hasHallucinatedCitation).length;

  return {
    totalCases: totalPlannedCases,
    completedCases: results.length,
    answerableCases: answerable.length,
    unanswerableCases: unanswerable.length,
    hitRateAtK: Number(hitRateAtK.toFixed(4)),
    mrr: Number(mrr.toFixed(4)),
    avgGroundedness: Number(avgGroundedness.toFixed(4)),
    avgCitationAccuracy: Number(avgCitationAccuracy.toFixed(4)),
    abstentionAccuracy: Number(abstentionAccuracy.toFixed(4)),
    latencyP50Ms,
    latencyP95Ms,
    totalTokens,
    totalCostUsd,
    retrievalMissCount,
    hallucinatedCitationCount,
  };
}
