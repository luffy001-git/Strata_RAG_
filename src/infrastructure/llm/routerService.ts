import {
  ABSTENTION_MESSAGE,
  buildStrictGroundedPrompts,
  evaluateAbstention,
} from '../../core/rag/grounding';
import { TopKMinHeap } from '../../core/rag/structures';
import {
  EvalCaseSchema,
  JudgeVerdictSchema,
  type EvalCase,
  type JudgeVerdict,
  type RetrievedChunk,
} from '../../domain/schemas';
import {
  embedTextsBatched,
  generateDraftEvalDataset,
  judgeGroundedAnswer,
  rerankCandidates,
  streamGroundedGeneration,
  streamRerankAndGenerate,
  type BatchEmbedOptions,
  type StreamRerankAndGenerateResult,
} from '../api/geminiClient';
import { checkEmbeddingCompatibility, createEmbeddingLock } from './dimensionLock';
import {
  completeOpenAiJson,
  embedOpenAiTexts,
  streamOpenAiChatCompletion,
} from './openaiCompatibleClient';
import {
  createDefaultRouterConfig,
  GEMINI_NATIVE_MODELS,
  GEMINI_NATIVE_PROFILE_ID,
} from './presets';
import {
  MultiProviderRouterConfigSchema,
  type EmbeddingDimensionLock,
  type MultiProviderRouterConfig,
  type PipelineRole,
  type ProviderProfile,
  type RouteAttribution,
} from './types';

const ROUTER_CONFIG_STORAGE_KEY = 'strata_llm_router_config_v1';

// In-memory only API key map per OpenAI-compatible profile (never persisted to localStorage)
const providerApiKeys = new Map<string, string>();
const configListeners = new Set<(config: MultiProviderRouterConfig) => void>();

let cachedConfig: MultiProviderRouterConfig | null = null;

function notifyConfigListeners(next: MultiProviderRouterConfig): void {
  for (const listener of configListeners) {
    listener(next);
  }
}

export function loadRouterConfig(): MultiProviderRouterConfig {
  if (cachedConfig) return cachedConfig;

  const fallback = createDefaultRouterConfig();
  if (typeof window === 'undefined') {
    cachedConfig = fallback;
    return fallback;
  }

  try {
    const raw = window.localStorage.getItem(ROUTER_CONFIG_STORAGE_KEY);
    if (!raw) {
      cachedConfig = fallback;
      return fallback;
    }
    const parsed = MultiProviderRouterConfigSchema.safeParse(JSON.parse(raw));
    if (!parsed.success) {
      cachedConfig = fallback;
      return fallback;
    }
    // Always guarantee Gemini Native co-provider profile exists
    const hasGemini = parsed.data.profiles.some((p) => p.id === GEMINI_NATIVE_PROFILE_ID);
    const profiles = hasGemini
      ? parsed.data.profiles
      : [fallback.profiles[0], ...parsed.data.profiles];
    cachedConfig = {
      ...parsed.data,
      profiles,
    };
    return cachedConfig;
  } catch {
    cachedConfig = fallback;
    return fallback;
  }
}

export function saveRouterConfig(next: MultiProviderRouterConfig): MultiProviderRouterConfig {
  const validated = MultiProviderRouterConfigSchema.parse(next);
  cachedConfig = validated;
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(ROUTER_CONFIG_STORAGE_KEY, JSON.stringify(validated));
    } catch {
      // Ignore storage quota errors cleanly
    }
  }
  notifyConfigListeners(validated);
  return validated;
}

export function subscribeRouterConfig(
  listener: (config: MultiProviderRouterConfig) => void
): () => void {
  configListeners.add(listener);
  return () => {
    configListeners.delete(listener);
  };
}

export function setProviderApiKey(profileId: string, apiKey: string): void {
  const trimmed = apiKey.trim();
  if (!trimmed) {
    providerApiKeys.delete(profileId);
  } else {
    providerApiKeys.set(profileId, trimmed);
  }
  notifyConfigListeners(loadRouterConfig());
}

export function getProviderApiKey(profileId: string): string {
  return providerApiKeys.get(profileId) ?? '';
}

export function hasProviderApiKey(profileId: string): boolean {
  return providerApiKeys.has(profileId);
}

export function getProfileById(
  config: MultiProviderRouterConfig,
  profileId: string
): ProviderProfile {
  return (
    config.profiles.find((p) => p.id === profileId) ??
    config.profiles.find((p) => p.id === GEMINI_NATIVE_PROFILE_ID) ??
    createDefaultRouterConfig().profiles[0]
  );
}

export function getActiveRoleTarget(
  role: PipelineRole,
  config: MultiProviderRouterConfig = loadRouterConfig()
): { profile: ProviderProfile; modelId: string } {
  const assignment = config.routing[role];
  const profile = getProfileById(config, assignment.providerId);
  return {
    profile,
    modelId: assignment.modelId || profile.defaultChatModel || 'auto',
  };
}

export function lockEmbeddingSpace(lock: EmbeddingDimensionLock | null): MultiProviderRouterConfig {
  const current = loadRouterConfig();
  return saveRouterConfig({
    ...current,
    embeddingLock: lock,
  });
}

export function ensureEmbeddingLockCompatibleForCorpus(
  corpusHasDocuments: boolean,
  observedDimensions?: number
): void {
  const config = loadRouterConfig();
  if (!corpusHasDocuments || !config.embeddingLock) return;
  const check = checkEmbeddingCompatibility(
    config.embeddingLock,
    config.routing.embedding,
    observedDimensions
  );
  if (!check.compatible) {
    throw new Error(check.reason ?? 'Embedding model/dimension lock mismatch.');
  }
}

export async function routeEmbedTexts(
  texts: string[],
  options: BatchEmbedOptions & {
    purpose?: 'index' | 'query';
    corpusHasDocuments?: boolean;
    allowRelock?: boolean;
  } = {}
): Promise<{
  embeddings: number[][];
  totalTokens: number;
  dimensions: number;
  attribution: RouteAttribution;
}> {
  const config = loadRouterConfig();
  const { profile, modelId } = getActiveRoleTarget('embedding', config);

  if (options.purpose === 'query' && options.corpusHasDocuments && config.embeddingLock) {
    const preCheck = checkEmbeddingCompatibility(config.embeddingLock, config.routing.embedding);
    if (!preCheck.compatible) {
      throw new Error(preCheck.reason ?? 'Embedding space mismatch.');
    }
  }

  let embeddings: number[][] = [];
  let totalTokens = 0;
  let dimensions = 0;
  let routedVia: string | null = null;

  if (profile.kind === 'gemini_native') {
    const res = await embedTextsBatched(texts, options);
    embeddings = res.embeddings;
    totalTokens = res.totalTokens;
    dimensions = embeddings[0]?.length ?? GEMINI_NATIVE_MODELS.embeddingDims;
    routedVia = 'google-genai';
  } else {
    const apiKey = getProviderApiKey(profile.id);
    const batchSize = options.batchSize ?? 16;
    const totalBatches = Math.max(1, Math.ceil(texts.length / batchSize));
    const allEmbeddings: number[][] = [];

    for (let i = 0; i < texts.length; i += batchSize) {
      const slice = texts.slice(i, i + batchSize);
      const res = await embedOpenAiTexts(profile, apiKey, modelId, slice, options.signal);
      allEmbeddings.push(...res.embeddings);
      totalTokens += res.totalTokens;
      dimensions = res.dimensions || dimensions;
      routedVia = res.routedVia ?? routedVia;
      options.onBatchComplete?.(Math.min(totalBatches, Math.floor(i / batchSize) + 1), totalBatches);
    }
    embeddings = allEmbeddings;
  }

  if (dimensions > 0) {
    if (options.allowRelock || (!config.embeddingLock && options.purpose === 'index')) {
      lockEmbeddingSpace(
        createEmbeddingLock({
          providerId: profile.id,
          providerName: profile.name,
          modelId,
          dimensions,
        })
      );
    } else if (config.embeddingLock && options.corpusHasDocuments) {
      const postCheck = checkEmbeddingCompatibility(
        config.embeddingLock,
        config.routing.embedding,
        dimensions
      );
      if (!postCheck.compatible) {
        throw new Error(postCheck.reason ?? 'Embedding dimension mismatch.');
      }
    }
  }

  return {
    embeddings,
    totalTokens,
    dimensions,
    attribution: {
      providerId: profile.id,
      providerName: profile.name,
      modelId,
      resolvedModel: modelId,
      routedVia,
    },
  };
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

async function rerankViaOpenAiRouter(
  profile: ProviderProfile,
  modelId: string,
  query: string,
  candidates: RetrievedChunk[],
  signal?: AbortSignal
): Promise<{
  scores: Array<{ chunkId: string; score: number; rationale: string }>;
  promptTokens: number;
  completionTokens: number;
  rerankMs: number;
}> {
  const start = performance.now();
  const apiKey = getProviderApiKey(profile.id);
  const formattedCandidates = candidates
    .map(
      (c, i) =>
        `[${i + 1}] chunkId="${c.chunkId}" (p.${c.pageNumber}, ${c.sectionHeader || 'Section'})\n${c.content.slice(0, 750)}`
    )
    .join('\n\n');

  const systemInstruction = `You are a strict RAG relevance reranker. Score each candidate chunk from 0.0 to 1.0 based solely on whether it directly answers the user query.
Return ONLY valid JSON: {"scores":[{"chunkId":"...","score":0.0,"rationale":"short 1-line reason"}]}`;

  const userPrompt = `Query: ${query}\n\nCandidate passages:\n${formattedCandidates}\n\nScore every candidate chunkId.`;

  const res = await completeOpenAiJson<{
    scores?: Array<{ chunkId?: string; score?: number; rationale?: string }>;
  }>(
    profile,
    apiKey,
    {
      model: modelId,
      systemInstruction,
      userPrompt,
      temperature: 0,
      maxTokens: 768,
    },
    signal
  );

  const scoreById = new Map<string, { score: number; rationale: string }>();
  for (const item of res.data.scores ?? []) {
    if (typeof item.chunkId === 'string') {
      const clamped = Math.max(0, Math.min(1, Number(item.score ?? 0)));
      scoreById.set(item.chunkId, {
        score: Number(clamped.toFixed(4)),
        rationale:
          typeof item.rationale === 'string' && item.rationale.trim()
            ? item.rationale.trim()
            : `Scored by ${res.resolvedModel ?? modelId}`,
      });
    }
  }

  const scores = candidates.map((c) => {
    const hit = scoreById.get(c.chunkId);
    return {
      chunkId: c.chunkId,
      score: hit?.score ?? 0,
      rationale: hit?.rationale ?? 'Not ranked relevant by router reranker.',
    };
  });

  return {
    scores,
    promptTokens: res.promptTokens,
    completionTokens: res.completionTokens,
    rerankMs: Math.max(1, Math.round(performance.now() - start)),
  };
}

export interface RoutedRerankAndGenerateResult extends StreamRerankAndGenerateResult {
  generationAttribution: RouteAttribution;
  rerankAttribution: RouteAttribution | null;
}

/**
 * Executes Stage 3 (Rerank) + Stage 4 (Abstention Guard) + Stage 5 (Grounded Streaming)
 * respecting independent Split Role Routing:
 * - Both Gemini Native -> ultra-fast unified `/api/gemini/rerank-and-stream` speculative pipeline
 * - Any OpenAI-compatible route -> independent per-stage dispatch with full `X-Routed-Via` attribution
 */
export async function routeRerankAndGenerate(
  payload: {
    query: string;
    candidates: RetrievedChunk[];
    topK: number;
    abstentionThreshold: number;
    useReranker: boolean;
  },
  callbacks: {
    onReranked?: (scores: Array<{ chunkId: string; score: number; rationale: string }>) => void;
    onToken?: (delta: string, accumulated: string) => void;
  },
  signal?: AbortSignal
): Promise<RoutedRerankAndGenerateResult> {
  const config = loadRouterConfig();
  const genTarget = getActiveRoleTarget('generation', config);
  const rerankTarget = getActiveRoleTarget('rerankAndJudge', config);

  const genIsGemini = genTarget.profile.kind === 'gemini_native';
  const rerankIsGemini = !payload.useReranker || rerankTarget.profile.kind === 'gemini_native';

  // Fast-path: both generation and rerank use Gemini Native -> unified speculative SSE pipeline
  if (genIsGemini && rerankIsGemini) {
    const result = await streamRerankAndGenerate(payload, callbacks, signal);
    return {
      ...result,
      generationAttribution: {
        providerId: genTarget.profile.id,
        providerName: genTarget.profile.name,
        modelId: GEMINI_NATIVE_MODELS.generation,
        resolvedModel: GEMINI_NATIVE_MODELS.generation,
        routedVia: 'google-genai',
      },
      rerankAttribution: payload.useReranker
        ? {
            providerId: rerankTarget.profile.id,
            providerName: rerankTarget.profile.name,
            modelId: GEMINI_NATIVE_MODELS.reranker,
            resolvedModel: GEMINI_NATIVE_MODELS.reranker,
            routedVia: 'google-genai',
          }
        : null,
    };
  }

  // Split-role or full OpenAI-compatible router execution
  let scores: Array<{ chunkId: string; score: number; rationale: string }> | null = null;
  let rerankMs = 0;
  let rerankPromptTokens = 0;
  let rerankCompletionTokens = 0;
  let finalCandidates = payload.candidates.slice(0, payload.topK).map((c, idx) => ({
    ...c,
    citationIndex: idx + 1,
  }));
  let rerankAttribution: RouteAttribution | null = null;

  if (payload.useReranker) {
    if (rerankTarget.profile.kind === 'gemini_native') {
      const t0 = performance.now();
      const rerankRes = await rerankCandidates(payload.query, payload.candidates, signal);
      rerankMs = Math.max(1, Math.round(performance.now() - t0));
      scores = rerankRes.scores;
      rerankPromptTokens = rerankRes.usage?.promptTokens ?? 0;
      rerankCompletionTokens = rerankRes.usage?.completionTokens ?? 0;
      rerankAttribution = {
        providerId: rerankTarget.profile.id,
        providerName: rerankTarget.profile.name,
        modelId: GEMINI_NATIVE_MODELS.reranker,
        resolvedModel: GEMINI_NATIVE_MODELS.reranker,
        routedVia: 'google-genai',
      };
    } else {
      const rerankRes = await rerankViaOpenAiRouter(
        rerankTarget.profile,
        rerankTarget.modelId,
        payload.query,
        payload.candidates,
        signal
      );
      rerankMs = rerankRes.rerankMs;
      scores = rerankRes.scores;
      rerankPromptTokens = rerankRes.promptTokens;
      rerankCompletionTokens = rerankRes.completionTokens;
      rerankAttribution = {
        providerId: rerankTarget.profile.id,
        providerName: rerankTarget.profile.name,
        modelId: rerankTarget.modelId,
        resolvedModel: rerankTarget.modelId,
        routedVia: null,
      };
    }

    finalCandidates = applyRerankScoresToTopK(payload.candidates, scores, payload.topK);
    callbacks.onReranked?.(scores);
  }

  const abstentionCheck = evaluateAbstention(finalCandidates, payload.abstentionThreshold);
  if (abstentionCheck.shouldAbstain) {
    return {
      scores,
      rerankMs,
      rerankPromptTokens,
      rerankCompletionTokens,
      speculativeHit: false,
      abstained: true,
      abstentionReason: abstentionCheck.reason,
      topScore: abstentionCheck.topScore,
      fullText: ABSTENTION_MESSAGE,
      ttftMs: 0,
      generateMs: 0,
      genPromptTokens: 0,
      genCompletionTokens: 0,
      generationAttribution: {
        providerId: genTarget.profile.id,
        providerName: genTarget.profile.name,
        modelId: genTarget.modelId,
        resolvedModel: null,
        routedVia: null,
      },
      rerankAttribution,
    };
  }

  const { systemInstruction, userPrompt } = buildStrictGroundedPrompts(
    payload.query,
    finalCandidates
  );

  if (genTarget.profile.kind === 'gemini_native') {
    const genRes = await streamGroundedGeneration(
      systemInstruction,
      userPrompt,
      (delta, acc) => callbacks.onToken?.(delta, acc),
      signal
    );
    return {
      scores,
      rerankMs,
      rerankPromptTokens,
      rerankCompletionTokens,
      speculativeHit: false,
      abstained: false,
      abstentionReason: null,
      topScore: abstentionCheck.topScore,
      fullText: genRes.fullText,
      ttftMs: genRes.ttftMs,
      generateMs: genRes.generateMs,
      genPromptTokens: genRes.promptTokens,
      genCompletionTokens: genRes.completionTokens,
      generationAttribution: {
        providerId: genTarget.profile.id,
        providerName: genTarget.profile.name,
        modelId: GEMINI_NATIVE_MODELS.generation,
        resolvedModel: GEMINI_NATIVE_MODELS.generation,
        routedVia: 'google-genai',
      },
      rerankAttribution,
    };
  }

  const apiKey = getProviderApiKey(genTarget.profile.id);
  const streamRes = await streamOpenAiChatCompletion(
    genTarget.profile,
    apiKey,
    {
      model: genTarget.modelId,
      systemInstruction,
      userPrompt,
      temperature: 0.1,
      maxTokens: 1024,
    },
    {
      onToken: (delta, acc) => callbacks.onToken?.(delta, acc),
    },
    signal
  );

  return {
    scores,
    rerankMs,
    rerankPromptTokens,
    rerankCompletionTokens,
    speculativeHit: false,
    abstained: false,
    abstentionReason: null,
    topScore: abstentionCheck.topScore,
    fullText: streamRes.fullText,
    ttftMs: streamRes.ttftMs,
    generateMs: streamRes.generateMs,
    genPromptTokens: streamRes.promptTokens,
    genCompletionTokens: streamRes.completionTokens,
    generationAttribution: {
      providerId: genTarget.profile.id,
      providerName: genTarget.profile.name,
      modelId: genTarget.modelId,
      resolvedModel: streamRes.resolvedModel,
      routedVia: streamRes.routedVia,
    },
    rerankAttribution,
  };
}

export async function routeJudgeGroundedAnswer(
  payload: {
    question: string;
    expectedAnswer: string;
    actualAnswer: string;
    isUnanswerable: boolean;
    abstained: boolean;
    chunks: Array<{ citationIndex: number; pageNumber: number; content: string }>;
  },
  signal?: AbortSignal
): Promise<JudgeVerdict> {
  const config = loadRouterConfig();
  const target = getActiveRoleTarget('rerankAndJudge', config);

  if (target.profile.kind === 'gemini_native') {
    return judgeGroundedAnswer(payload, signal);
  }

  const apiKey = getProviderApiKey(target.profile.id);
  const sources = payload.chunks
    .map((c) => `[${c.citationIndex}] (p.${c.pageNumber}): ${c.content.slice(0, 650)}`)
    .join('\n\n');

  const systemInstruction = `You are a strict RAG evaluation judge. Evaluate whether the actual answer is strictly grounded in the retrieved passages and uses accurate [N] citations.
Return ONLY valid JSON:
{"groundednessScore":0.0,"citationAccuracyScore":0.0,"hasHallucinatedCitation":false,"rationale":"1-2 sentences"}`;

  const userPrompt = `Question: ${payload.question}
Unanswerable Case: ${payload.isUnanswerable}
Model Abstained: ${payload.abstained}
Expected Answer: ${payload.expectedAnswer}
Actual Answer: ${payload.actualAnswer}

Retrieved Sources:
${sources}`;

  const res = await completeOpenAiJson<Record<string, unknown>>(
    target.profile,
    apiKey,
    {
      model: target.modelId,
      systemInstruction,
      userPrompt,
      temperature: 0,
      maxTokens: 320,
    },
    signal
  );

  return JudgeVerdictSchema.parse({
    groundednessScore: Math.max(0, Math.min(1, Number(res.data.groundednessScore ?? 0))),
    citationAccuracyScore: Math.max(0, Math.min(1, Number(res.data.citationAccuracyScore ?? 0))),
    hasHallucinatedCitation: Boolean(res.data.hasHallucinatedCitation),
    rationale:
      typeof res.data.rationale === 'string' && res.data.rationale.trim()
        ? res.data.rationale.trim()
        : `Evaluated via ${res.resolvedModel ?? target.modelId}`,
  });
}

export async function routeGenerateDraftEvalDataset(
  payload: {
    documentTitle: string;
    chunks: Array<{ pageNumber: number; sectionHeader: string; content: string }>;
    targetCount: number;
  },
  signal?: AbortSignal
): Promise<EvalCase[]> {
  const config = loadRouterConfig();
  const target = getActiveRoleTarget('generation', config);

  if (target.profile.kind === 'gemini_native') {
    return generateDraftEvalDataset(payload, signal);
  }

  const apiKey = getProviderApiKey(target.profile.id);
  const maxExcerpts = 36;
  const selectedChunks =
    payload.chunks.length <= maxExcerpts
      ? payload.chunks
      : Array.from({ length: maxExcerpts }, (_, idx) => {
          const pos = Math.floor((idx * (payload.chunks.length - 1)) / (maxExcerpts - 1));
          return payload.chunks[pos];
        });
  const chunkDigest = selectedChunks
    .map((c, idx) => `Passage ${idx + 1} (Page ${c.pageNumber}, ${c.sectionHeader}):\n${c.content.slice(0, 500)}`)
    .join('\n\n');

  const systemInstruction = `Generate a JSON object with a "cases" array of ${payload.targetCount} RAG evaluation test cases for the document "${payload.documentTitle}". Include ~80% answerable technical questions with verbatim ground_truth_snippet and expected_page, plus ~20% unanswerable trap questions (is_unanswerable: true, ground_truth_snippet: "", expected_page: null).
Return ONLY valid JSON: {"cases":[{"id":"gen_001","question":"...","expected_answer":"...","ground_truth_snippet":"...","expected_page":1,"is_unanswerable":false}]}`;

  const res = await completeOpenAiJson<{ cases?: unknown[] }>(
    target.profile,
    apiKey,
    {
      model: target.modelId,
      systemInstruction,
      userPrompt: chunkDigest,
      temperature: 0.2,
      maxTokens: 3200,
    },
    signal
  );

  const rawCases = Array.isArray(res.data.cases) ? res.data.cases : [];
  const valid: EvalCase[] = [];
  for (let i = 0; i < rawCases.length; i++) {
    const parsed = EvalCaseSchema.safeParse(rawCases[i]);
    if (parsed.success) valid.push(parsed.data);
  }
  return valid;
}
