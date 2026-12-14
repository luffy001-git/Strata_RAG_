import type {
  RetrievalTrace,
  RetrievedChunk,
  StageLatencies,
  StrategyConfig,
} from '../../domain/schemas';
import {
  routeEmbedTexts,
  routeRerankAndGenerate,
} from '../../infrastructure/llm/routerService';
import type { IRagRepository } from '../../infrastructure/db/repository';
import { generateId } from '../ingestion/hash';
import { estimateTokenCount } from './chunkers';
import {
  ABSTENTION_MESSAGE,
  estimateCostUsd,
  evaluateAbstention,
  extractCitedIndices,
  isAbstentionAnswer,
} from './grounding';
import { TopKMinHeap } from './structures';

export interface ExecuteRagQueryParams {
  query: string;
  documentIds: string[];
  strategy: StrategyConfig;
  repository: IRagRepository;
  persistTrace?: boolean;
  onStageChange?: (stage: 'embedding' | 'retrieving' | 'reranking' | 'generating') => void;
  onRetrievedChunks?: (chunks: RetrievedChunk[]) => void;
  onToken?: (delta: string, accumulated: string) => void;
  signal?: AbortSignal;
}

function applyRerankScoresToTopK(
  candidates: RetrievedChunk[],
  scores: Array<{ chunkId: string; score: number; rationale: string }>,
  topK: number
): RetrievedChunk[] {
  const scoreMap = new Map(scores.map((s) => [s.chunkId, s]));
  const topHeap = new TopKMinHeap<RetrievedChunk>(topK, (item) => item.effectiveScore);

  for (let i = 0; i < candidates.length; i++) {
    const chunk = candidates[i];
    const hit = scoreMap.get(chunk.chunkId);
    const rScore = hit ? Number(hit.score.toFixed(4)) : 0;
    topHeap.push({
      ...chunk,
      rerankScore: rScore,
      rerankRationale: hit?.rationale ?? 'Not scored by reranker.',
      effectiveScore: rScore,
    });
  }

  return topHeap.toSortedDescending().map((chunk, idx) => ({
    ...chunk,
    citationIndex: idx + 1,
  }));
}

export async function executeRagQuery(params: ExecuteRagQueryParams): Promise<RetrievalTrace> {
  const {
    query,
    documentIds,
    strategy,
    repository,
    persistTrace = true,
    onStageChange,
    onRetrievedChunks,
    onToken,
    signal,
  } = params;

  const totalStart = performance.now();

  // Stage 1: Embed query (skip API call if pure BM25 mode; hits O(1) client LRU cache on repeat queries)
  let queryEmbedding: number[] = [];
  let embedMs = 0;
  let embeddingTokens = 0;

  if (strategy.retrievalMode === 'dense' || strategy.retrievalMode === 'hybrid') {
    onStageChange?.('embedding');
    const embedStart = performance.now();
    const embedRes = await routeEmbedTexts([query], {
      batchSize: 1,
      concurrency: 1,
      purpose: 'query',
      corpusHasDocuments: documentIds.length > 0,
      signal,
    });
    queryEmbedding = embedRes.embeddings[0] ?? [];
    embeddingTokens = embedRes.totalTokens;
    embedMs = Math.round(performance.now() - embedStart);
  }

  // Stage 2: Indexed hybrid retrieval (O(N log K) Float32Array dot + O(sum df + M log K) BM25 inverted index)
  onStageChange?.('retrieving');
  const retrieveStart = performance.now();
  const fetchK = strategy.useReranker
    ? Math.min(10, Math.max(strategy.topK + 2, 6))
    : strategy.topK;
  const rawCandidates = await repository.hybridSearch({
    query,
    queryEmbedding,
    documentIds,
    mode: strategy.retrievalMode,
    topK: fetchK,
    rrfK: strategy.rrfK,
  });
  const rawRetrieveMs = performance.now() - retrieveStart;
  const retrieveMs = rawRetrieveMs < 10 ? Number(rawRetrieveMs.toFixed(2)) : Math.round(rawRetrieveMs);

  let finalCandidates = rawCandidates.slice(0, strategy.topK).map((chunk, idx) => ({
    ...chunk,
    citationIndex: idx + 1,
  }));

  // Emit initial retrieved chunks immediately so the inspector populates while rerank+stream runs
  onRetrievedChunks?.(finalCandidates);

  // Fast-path empty corpus / zero matches without touching the generation endpoint
  if (rawCandidates.length === 0) {
    const abstentionCheck = evaluateAbstention([], strategy.abstentionThreshold);
    onToken?.(ABSTENTION_MESSAGE, ABSTENTION_MESSAGE);
    const totalMs = Math.round(performance.now() - totalStart);
    const trace: RetrievalTrace = {
      id: generateId('trc'),
      query,
      documentIds,
      strategy,
      answer: ABSTENTION_MESSAGE,
      abstained: true,
      abstentionReason: abstentionCheck.reason,
      topConfidenceScore: 0,
      citedChunkIndices: [],
      retrievedChunks: [],
      latencies: {
        embedMs,
        retrieveMs,
        rerankMs: 0,
        ttftMs: 0,
        generateMs: 0,
        totalMs,
      },
      usage: {
        embeddingTokens,
        promptTokens: 0,
        completionTokens: 0,
        totalTokens: embeddingTokens,
        estimatedCostUsd: estimateCostUsd(embeddingTokens, 0, 0),
      },
      createdAt: new Date().toISOString(),
    };
    if (persistTrace) await repository.saveTrace(trace);
    return trace;
  }

  // Stage 3 + 4 + 5: Split Role Routing across Gemini Native or OpenAI-compatible router
  onStageChange?.(strategy.useReranker ? 'reranking' : 'generating');

  const pipelineResult = await routeRerankAndGenerate(
    {
      query,
      candidates: rawCandidates,
      topK: strategy.topK,
      abstentionThreshold: strategy.abstentionThreshold,
      useReranker: strategy.useReranker,
    },
    {
      onReranked: (scores) => {
        finalCandidates = applyRerankScoresToTopK(rawCandidates, scores, strategy.topK);
        onRetrievedChunks?.(finalCandidates);
        onStageChange?.('generating');
      },
      onToken: (delta, accumulated) => onToken?.(delta, accumulated),
    },
    signal
  );

  if (strategy.useReranker && pipelineResult.scores) {
    finalCandidates = applyRerankScoresToTopK(rawCandidates, pipelineResult.scores, strategy.topK);
  }

  const abstentionCheck = evaluateAbstention(finalCandidates, strategy.abstentionThreshold);
  let answer = pipelineResult.fullText.trim();
  let abstained = pipelineResult.abstained;
  let abstentionReason = pipelineResult.abstentionReason;

  if (abstained) {
    answer = ABSTENTION_MESSAGE;
    onToken?.(answer, answer);
  } else if (isAbstentionAnswer(answer)) {
    abstained = true;
    abstentionReason =
      'Model enforced strict grounding refusal because retrieved passages lacked direct evidence.';
  }

  const totalMs = Math.round(performance.now() - totalStart);
  const genPromptTokens =
    pipelineResult.genPromptTokens || (abstained ? 0 : estimateTokenCount(query) + finalCandidates.reduce((s, c) => s + c.tokenCount, 0));
  const genCompletionTokens =
    pipelineResult.genCompletionTokens || (abstained ? 0 : estimateTokenCount(answer));
  const promptTokens = pipelineResult.rerankPromptTokens + genPromptTokens;
  const completionTokens = pipelineResult.rerankCompletionTokens + genCompletionTokens;
  const totalTokens = embeddingTokens + promptTokens + completionTokens;

  const latencies: StageLatencies = {
    embedMs,
    retrieveMs,
    rerankMs: pipelineResult.rerankMs,
    ttftMs: pipelineResult.ttftMs,
    generateMs: pipelineResult.generateMs,
    totalMs,
  };

  const trace: RetrievalTrace = {
    id: generateId('trc'),
    query,
    documentIds,
    strategy,
    answer,
    abstained,
    abstentionReason,
    topConfidenceScore: Number(
      (pipelineResult.topScore ?? abstentionCheck.topScore).toFixed(4)
    ),
    citedChunkIndices: abstained ? [] : extractCitedIndices(answer, finalCandidates.length),
    retrievedChunks: finalCandidates,
    latencies,
    usage: {
      embeddingTokens,
      promptTokens,
      completionTokens,
      totalTokens,
      estimatedCostUsd: estimateCostUsd(embeddingTokens, promptTokens, completionTokens),
    },
    routedProvider: pipelineResult.generationAttribution.providerName,
    routedModel:
      pipelineResult.generationAttribution.resolvedModel ??
      pipelineResult.generationAttribution.modelId,
    routedVia: pipelineResult.generationAttribution.routedVia ?? null,
    createdAt: new Date().toISOString(),
  };

  if (persistTrace) {
    await repository.saveTrace(trace);
  }

  return trace;
}
