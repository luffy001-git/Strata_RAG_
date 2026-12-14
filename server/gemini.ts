import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { ABSTENTION_MESSAGE, isAbstentionAnswer } from '../src/core/rag/grounding.ts';
import {
  buildCitationPermutation,
  buildSubsetCitationMap,
  remapAndValidateSupersetAnswer,
  StreamingCitationRemapper,
} from '../src/core/rag/pipelineUtils.ts';
import { LruCache, TopKMinHeap } from '../src/core/rag/structures.ts';
import { hashApiKeyFingerprint } from './keyStore.ts';

const GENERATION_MODEL = 'gemini-3.5-flash-lite';
const EMBEDDING_MODEL = 'gemini-embedding-2';
const RERANK_DECISION_MODEL = 'gemini-decision-1';
const TARGET_EMBEDDING_DIM = 768;

const RERANK_RUBRIC_LEVELS = [
  'Unrelated to query',
  'Weakly related, lacks answer',
  'Partial supporting context',
  'Direct factual answer',
];

const RERANK_SHORT_LABELS = [
  'Unrelated to query',
  'Weakly related context',
  'Partial supporting context',
  'Direct factual answer',
];

// Bounded O(1) LRU caches (~1.5 MB max for 512 x 768-dim Float32Array vectors)
const serverEmbedCache = new LruCache<string, Float32Array>(512, 15 * 60 * 1000);
const serverRerankCache = new LruCache<
  string,
  {
    scores: Array<{ chunkId: string; score: number; rationale: string }>;
    usage: { promptTokens: number; completionTokens: number };
  }
>(256, 15 * 60 * 1000);

// Bounded per-key client caches keyed by SHA-256 fingerprint (never raw key material)
const aiClientCache = new LruCache<string, GoogleGenAI>(16, 30 * 60 * 1000);
const decisionsClientCache = new LruCache<string, GoogleGenAI>(16, 30 * 60 * 1000);

function resolveEffectiveApiKey(apiKeyOverride?: string): { apiKey: string; fingerprint: string } {
  const apiKey = apiKeyOverride?.trim() || process.env.GEMINI_API_KEY?.trim() || '';
  if (!apiKey) {
    throw new Error(
      'No Gemini API key is configured. Add your API key using the API Key button in the top bar or configure GEMINI_API_KEY on the server.'
    );
  }
  return { apiKey, fingerprint: hashApiKeyFingerprint(apiKey) };
}

function getAiClient(apiKeyOverride?: string): { ai: GoogleGenAI; fingerprint: string } {
  const { apiKey, fingerprint } = resolveEffectiveApiKey(apiKeyOverride);
  let client = aiClientCache.get(fingerprint);
  if (!client) {
    client = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
    aiClientCache.set(fingerprint, client);
  }
  return { ai: client, fingerprint };
}

function getDecisionsClient(apiKeyOverride?: string): { ai: GoogleGenAI; fingerprint: string } {
  const { apiKey, fingerprint } = resolveEffectiveApiKey(apiKeyOverride);
  let client = decisionsClientCache.get(fingerprint);
  if (!client) {
    // Decisions API (gemini-decision-1) requires apiVersion: "v1beta"
    client = new GoogleGenAI({
      apiKey,
      apiVersion: 'v1beta',
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
    decisionsClientCache.set(fingerprint, client);
  }
  return { ai: client, fingerprint };
}

/**
 * Verifies a user-supplied Gemini API key live against the Gemini API with a minimal 1-token call.
 * Does not cache the client unless the call succeeds.
 */
export async function verifyApiKeyServer(rawApiKey: string): Promise<{ latencyMs: number }> {
  const apiKey = rawApiKey.trim();
  const start = performance.now();
  const probeClient = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });

  const response = await probeClient.models.embedContent({
    model: EMBEDDING_MODEL,
    contents: [{ parts: [{ text: 'ping' }] }],
    config: { outputDimensionality: TARGET_EMBEDDING_DIM },
  });

  const values = response.embeddings?.[0]?.values;
  if (!values || values.length === 0) {
    throw new Error('Gemini API key verification returned an empty embedding response.');
  }

  return { latencyMs: Math.round(performance.now() - start) };
}

function getHttpStatus(err: unknown): number {
  if (typeof err === 'object' && err !== null) {
    if ('status' in err && typeof (err as { status: unknown }).status === 'number') {
      return (err as { status: number }).status;
    }
    if ('code' in err && typeof (err as { code: unknown }).code === 'number') {
      return (err as { code: number }).code;
    }
  }
  return 500;
}

async function withServerRetry<T>(fn: () => Promise<T>, maxRetries = 3): Promise<T> {
  let attempt = 0;
  while (true) {
    try {
      return await fn();
    } catch (err) {
      const status = getHttpStatus(err);
      const retryable = status === 429 || status === 502 || status === 503 || status === 504;
      if (!retryable || attempt >= maxRetries) {
        throw err;
      }
      const delay = 500 * Math.pow(2, attempt) + Math.random() * 250;
      attempt += 1;
      await new Promise((resolve) => setTimeout(resolve, delay));
    }
  }
}

export function formatGeminiError(
  err: unknown,
  isCustomKey = false
): { status: number; message: string } {
  const status = getHttpStatus(err);
  const rawMessage = err instanceof Error ? err.message : 'Unexpected Gemini API error';

  if (
    status === 401 ||
    status === 403 ||
    rawMessage.includes('PERMISSION_DENIED') ||
    rawMessage.includes('API_KEY_INVALID') ||
    rawMessage.toLowerCase().includes('api key not valid')
  ) {
    return {
      status: 403,
      message: isCustomKey
        ? 'Your custom Gemini API key was rejected by Google AI. Check or update it in the API Key menu.'
        : 'Gemini API authentication failed. Add a valid key via the API Key button or update Settings > Secrets.',
    };
  }
  if (status === 429 || rawMessage.includes('RESOURCE_EXHAUSTED')) {
    return {
      status: 429,
      message: isCustomKey
        ? 'Quota limit reached (429) for your custom Gemini API key. Retry shortly or switch keys in the API Key menu.'
        : 'Gemini API rate limit reached (429). Retry shortly or add your own key in the API Key menu.',
    };
  }
  return {
    status: status >= 400 && status < 600 ? status : 500,
    message: rawMessage.slice(0, 400),
  };
}

export async function embedTextsServer(
  texts: string[],
  apiKeyOverride?: string
): Promise<{
  embeddings: number[][];
  dimensions: number;
  tokenCount: number;
}> {
  const { ai, fingerprint } = getAiClient(apiKeyOverride);
  const results: Array<number[] | null> = new Array(texts.length).fill(null);
  const uncachedIndices: number[] = [];
  const uncachedTexts: string[] = [];

  for (let i = 0; i < texts.length; i++) {
    const key = `${fingerprint}::${texts[i].trim()}`;
    const cached = serverEmbedCache.get(key);
    if (cached) {
      results[i] = Array.from(cached);
    } else {
      uncachedIndices.push(i);
      uncachedTexts.push(texts[i]);
    }
  }

  let approxTokens = 0;

  if (uncachedTexts.length > 0) {
    const UPSTREAM_EMBED_BATCH = 80;

    for (let offset = 0; offset < uncachedTexts.length; offset += UPSTREAM_EMBED_BATCH) {
      const sliceTexts = uncachedTexts.slice(offset, offset + UPSTREAM_EMBED_BATCH);
      const sliceIndices = uncachedIndices.slice(offset, offset + UPSTREAM_EMBED_BATCH);
      const contentItems = sliceTexts.map((text) => ({ parts: [{ text }] }));

      const callEmbed = async (withOutputDim: boolean) =>
        withServerRetry(() =>
          ai.models.embedContent({
            model: EMBEDDING_MODEL,
            contents: contentItems,
            ...(withOutputDim ? { config: { outputDimensionality: TARGET_EMBEDDING_DIM } } : {}),
          })
        );

      let response;
      try {
        response = await callEmbed(true);
      } catch (err) {
        const msg = err instanceof Error ? err.message.toLowerCase() : '';
        if (msg.includes('outputdimensionality') || msg.includes('output_dimensionality')) {
          response = await callEmbed(false);
        } else {
          throw err;
        }
      }

      const fetched = (response.embeddings ?? []).map((item) => item.values ?? []);
      if (fetched.length !== sliceTexts.length || fetched.some((v) => v.length === 0)) {
        throw new Error('Embedding service returned incomplete vectors.');
      }

      for (let i = 0; i < sliceIndices.length; i++) {
        const origIdx = sliceIndices[i];
        const vec = fetched[i];
        results[origIdx] = vec;
        serverEmbedCache.set(`${fingerprint}::${texts[origIdx].trim()}`, Float32Array.from(vec));
      }
    }

    approxTokens = uncachedTexts.reduce((sum, t) => sum + Math.max(1, Math.ceil(t.length / 4)), 0);
  }

  const finalEmbeddings = results as number[][];
  return {
    embeddings: finalEmbeddings,
    dimensions: finalEmbeddings[0]?.length ?? TARGET_EMBEDDING_DIM,
    tokenCount: approxTokens,
  };
}

export interface RerankCandidateInput {
  chunkId: string;
  sectionHeader: string;
  pageNumber: number;
  content: string;
}

/**
 * Extracts a compact query-focused window in O(L) so reranker prefill
 * stays small without missing query-matching terms deep inside long chunks.
 */
function extractQueryFocusedSnippet(content: string, queryTerms: string[], maxChars = 420): string {
  const normalized = content.replace(/\s+/g, ' ').trim();
  if (normalized.length <= maxChars) return normalized;

  const lower = normalized.toLowerCase();
  let bestPos = 0;

  if (queryTerms.length > 0) {
    let firstMatch = -1;
    for (let i = 0; i < queryTerms.length; i++) {
      const idx = lower.indexOf(queryTerms[i]);
      if (idx !== -1 && (firstMatch === -1 || idx < firstMatch)) {
        firstMatch = idx;
      }
    }
    if (firstMatch > 100) {
      bestPos = Math.max(0, Math.min(normalized.length - maxChars, firstMatch - 100));
    }
  }

  return normalized.slice(bestPos, bestPos + maxChars);
}

/**
 * Zero-output-token calibrated cross-encoder reranker powered by Gemini Decisions API (gemini-decision-1).
 * Evaluates all candidates in a single forward pass with 0 generated output tokens,
 * eliminating autoregressive JSON decoding latency completely.
 */
export async function rerankCandidatesServer(
  query: string,
  candidates: RerankCandidateInput[],
  apiKeyOverride?: string
): Promise<{
  scores: Array<{ chunkId: string; score: number; rationale: string }>;
  usage: { promptTokens: number; completionTokens: number };
}> {
  if (candidates.length === 0) {
    return { scores: [], usage: { promptTokens: 0, completionTokens: 0 } };
  }

  const { ai: decisionsAi, fingerprint } = getDecisionsClient(apiKeyOverride);
  const cacheKey = `${fingerprint}::${query.trim().toLowerCase()}::${candidates.map((c) => c.chunkId).join(',')}`;
  const cached = serverRerankCache.get(cacheKey);
  if (cached) {
    return {
      scores: cached.scores,
      usage: { promptTokens: 0, completionTokens: 0 },
    };
  }
  const queryTerms = query
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length >= 3);

  const passagesText = candidates
    .map((c, idx) => {
      const snippet = extractQueryFocusedSnippet(c.content, queryTerms, 340);
      return `P${idx} (p.${c.pageNumber}${c.sectionHeader ? ` | ${c.sectionHeader}` : ''}): ${snippet}`;
    })
    .join('\n\n');

  const sharedInput = `Q: ${query}\n\n${passagesText}`;

  const questions: Record<
    string,
    { type: 'score'; instructions: string; criteria: string[] }
  > = {};

  for (let idx = 0; idx < candidates.length; idx++) {
    questions[`p_${idx}`] = {
      type: 'score',
      instructions: `Relevance of P${idx} to Q.`,
      criteria: RERANK_RUBRIC_LEVELS,
    };
  }

  const decisionResponse = await withServerRetry(() =>
    decisionsAi.decisions.create({
      model: RERANK_DECISION_MODEL,
      input: sharedInput,
      questions,
    })
  );

  if (!decisionResponse.answers) {
    throw new Error('Decisions reranker returned empty answers (input may have been blocked).');
  }

  const maxLevel = RERANK_RUBRIC_LEVELS.length - 1;
  const scores: Array<{ chunkId: string; score: number; rationale: string }> = [];

  for (let idx = 0; idx < candidates.length; idx++) {
    const ans = decisionResponse.answers[`p_${idx}`];
    if (ans && ans.type === 'score') {
      const normalizedScore = Math.max(0, Math.min(1, ans.score / maxLevel));
      let topLevelIdx = Math.round(ans.score);
      if (ans.probabilities) {
        let bestProb = -1;
        for (const [lvlKey, prob] of Object.entries(ans.probabilities)) {
          if (prob > bestProb) {
            bestProb = prob;
            topLevelIdx = Number.parseInt(lvlKey, 10);
          }
        }
      }
      const clampedLvl = Math.max(0, Math.min(RERANK_SHORT_LABELS.length - 1, topLevelIdx));
      const confPct = Math.round((ans.confidence ?? normalizedScore) * 100);
      scores.push({
        chunkId: candidates[idx].chunkId,
        score: Number(normalizedScore.toFixed(4)),
        rationale: `${RERANK_SHORT_LABELS[clampedLvl]} (${confPct}% calibrated conf.)`,
      });
    } else {
      scores.push({
        chunkId: candidates[idx].chunkId,
        score: 0,
        rationale: 'Unscored by decision rubric.',
      });
    }
  }

  const promptTokens =
    decisionResponse.usage?.total_input_tokens ??
    Math.max(1, Math.ceil(sharedInput.length / 4));

  const result = {
    scores,
    usage: {
      promptTokens,
      completionTokens: 0,
    },
  };

  serverRerankCache.set(cacheKey, result);
  return result;
}

export async function streamGenerateGroundedServer(
  systemInstruction: string,
  userPrompt: string,
  callbacks: {
    onToken: (text: string) => void;
    onUsage: (promptTokens: number, completionTokens: number) => void;
  },
  isAborted: () => boolean,
  apiKeyOverride?: string
): Promise<void> {
  const { ai } = getAiClient(apiKeyOverride);

  const stream = await withServerRetry(() =>
    ai.models.generateContentStream({
      model: GENERATION_MODEL,
      contents: userPrompt,
      config: {
        systemInstruction,
        thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
      },
    })
  );

  let lastPromptTokens = 0;
  let lastCompletionTokens = 0;

  for await (const chunk of stream) {
    if (isAborted()) break;
    const text = chunk.text;
    if (text) {
      callbacks.onToken(text);
    }
    if (chunk.usageMetadata) {
      lastPromptTokens = chunk.usageMetadata.promptTokenCount ?? lastPromptTokens;
      lastCompletionTokens = chunk.usageMetadata.candidatesTokenCount ?? lastCompletionTokens;
    }
  }

  callbacks.onUsage(lastPromptTokens, lastCompletionTokens);
}

export interface PipelinedCandidateInput {
  chunkId: string;
  sectionHeader: string;
  pageNumber: number;
  content: string;
  effectiveScore: number;
}

function buildCompactGroundedPromptsServer(
  query: string,
  chunks: Array<{ pageNumber: number; sectionHeader: string; content: string }>
): { systemInstruction: string; userPrompt: string } {
  const systemInstruction = [
    'Strict evidence-grounded technical QA engine.',
    '1. Answer ONLY from CONTEXT CHUNKS. Never invent facts or defaults.',
    '2. Cite every factual claim inline with [N] (e.g. [1], [1][2]).',
    `3. If chunks lack sufficient evidence, reply ONLY with: "${ABSTENTION_MESSAGE}"`,
    '4. Be concise, direct, and technical (short bullets or 2-4 crisp sentences).',
  ].join('\n');

  const contextBlock = chunks
    .map(
      (c, idx) =>
        `[${idx + 1}] (p.${c.pageNumber}${c.sectionHeader ? ` | ${c.sectionHeader}` : ''})\n${c.content.replace(/[ \t]+/g, ' ').trim()}`
    )
    .join('\n---\n');

  return {
    systemInstruction,
    userPrompt: `CONTEXT:\n${contextBlock}\n\nQUESTION: ${query}\nANSWER:`,
  };
}

/**
 * Unified server-side pipeline that overlaps zero-output-token reranking (gemini-decision-1)
 * with speculative streaming generation (gemini-3.5-flash-lite) over a single SSE connection.
 *
 * - Eliminates the browser <-> server RTT between reranking and generation.
 * - On speculative hit (reranked Top-K set matches hybrid Top-K set), buffered tokens flush
 *   immediately through StreamingCitationRemapper, collapsing post-rerank TTFT toward ~0-150ms.
 * - On abstention or Top-K set mismatch, speculative stream is aborted cleanly with zero compromise.
 */
export async function streamRerankAndGenerateServer(
  payload: {
    query: string;
    candidates: PipelinedCandidateInput[];
    topK: number;
    abstentionThreshold: number;
    useReranker: boolean;
  },
  callbacks: {
    onReranked: (data: {
      scores: Array<{ chunkId: string; score: number; rationale: string }>;
      rerankMs: number;
      rerankPromptTokens: number;
      rerankCompletionTokens: number;
      speculativeHit: boolean;
    }) => void;
    onAbstained: (data: { topScore: number; reason: string }) => void;
    onToken: (text: string) => void;
    onUsage: (promptTokens: number, completionTokens: number) => void;
  },
  isAborted: () => boolean,
  apiKeyOverride?: string
): Promise<void> {
  const { query, candidates, topK, abstentionThreshold, useReranker } = payload;

  if (candidates.length === 0) {
    callbacks.onAbstained({
      topScore: 0,
      reason: 'Zero candidate chunks matched the query across the selected corpus.',
    });
    return;
  }

  if (!useReranker) {
    const selected = candidates.slice(0, topK);
    const topScore = selected.reduce((m, c) => Math.max(m, c.effectiveScore), 0);
    if (topScore < abstentionThreshold) {
      callbacks.onAbstained({
        topScore,
        reason: `Top retrieval confidence (${topScore.toFixed(3)}) fell below configured abstention threshold (${abstentionThreshold.toFixed(2)}).`,
      });
      return;
    }

    const { systemInstruction, userPrompt } = buildCompactGroundedPromptsServer(query, selected);
    await streamGenerateGroundedServer(
      systemInstruction,
      userPrompt,
      { onToken: callbacks.onToken, onUsage: callbacks.onUsage },
      isAborted,
      apiKeyOverride
    );
    return;
  }

  const rerankStart = performance.now();
  const { fingerprint } = resolveEffectiveApiKey(apiKeyOverride);
  // If rerank scores are already cached in memory (0ms lookup), skip buffered speculation
  // so warm queries stream live tokens directly over exact rerankedTopK with lowest TTFT.
  const rerankCacheKey = `${fingerprint}::${query.trim().toLowerCase()}::${candidates.map((c) => c.chunkId).join(',')}`;
  const isRerankCached = Boolean(serverRerankCache.get(rerankCacheKey));

  // On cold queries, speculate over the full candidate pool (superset of rerankedTopK) so
  // Top-K tail swaps remain speculative hits while every cited index is strictly verified.
  const specCandidates = candidates;
  const specTopScore = specCandidates.reduce((m, c) => Math.max(m, c.effectiveScore), 0);
  const shouldSpeculate =
    !isRerankCached &&
    specCandidates.length > 0 &&
    specTopScore >= Math.max(0.25, abstentionThreshold * 0.8);

  const specState: {
    cancelled: boolean;
    liveCallback: ((delta: string) => void) | null;
    buffer: string[];
    promptTokens: number;
    completionTokens: number;
    error: unknown;
  } = {
    cancelled: false,
    liveCallback: null,
    buffer: [],
    promptTokens: 0,
    completionTokens: 0,
    error: null,
  };

  const specPromise = shouldSpeculate
    ? (async () => {
        try {
          const { systemInstruction, userPrompt } = buildCompactGroundedPromptsServer(
            query,
            specCandidates
          );
          const { ai } = getAiClient(apiKeyOverride);
          const stream = await withServerRetry(() =>
            ai.models.generateContentStream({
              model: GENERATION_MODEL,
              contents: userPrompt,
              config: {
                systemInstruction,
                thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
              },
            })
          );

          for await (const chunk of stream) {
            if (specState.cancelled || isAborted()) break;
            const text = chunk.text;
            if (text) {
              if (specState.liveCallback) {
                specState.liveCallback(text);
              } else {
                specState.buffer.push(text);
              }
            }
            if (chunk.usageMetadata) {
              specState.promptTokens = chunk.usageMetadata.promptTokenCount ?? specState.promptTokens;
              specState.completionTokens =
                chunk.usageMetadata.candidatesTokenCount ?? specState.completionTokens;
            }
          }
        } catch (err) {
          specState.error = err;
        }
      })()
    : null;

  let rerankRes;
  try {
    rerankRes = await rerankCandidatesServer(query, candidates, apiKeyOverride);
  } catch (err) {
    specState.cancelled = true;
    throw err;
  }

  const rerankMs = Math.round(performance.now() - rerankStart);
  const scoreMap = new Map(rerankRes.scores.map((s) => [s.chunkId, s]));
  const topHeap = new TopKMinHeap<{ candidate: PipelinedCandidateInput; score: number }>(
    topK,
    (item) => item.score
  );

  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    const hit = scoreMap.get(c.chunkId);
    topHeap.push({ candidate: c, score: hit ? hit.score : 0 });
  }

  const rerankedEntries = topHeap.toSortedDescending();
  const rerankedTopK = rerankedEntries.map((e) => e.candidate);
  const topRerankScore = rerankedEntries[0]?.score ?? 0;
  const shouldAbstain = topRerankScore < abstentionThreshold;

  const specIds = specCandidates.map((c) => c.chunkId);
  const rerankedIds = rerankedTopK.map((c) => c.chunkId);

  const exactPermutation =
    !shouldAbstain && shouldSpeculate
      ? buildCitationPermutation(specIds, rerankedIds)
      : null;

  const canUseSuperset =
    !shouldAbstain &&
    shouldSpeculate &&
    !exactPermutation &&
    specPromise !== null &&
    !specState.error;

  callbacks.onReranked({
    scores: rerankRes.scores,
    rerankMs,
    rerankPromptTokens: rerankRes.usage.promptTokens,
    rerankCompletionTokens: rerankRes.usage.completionTokens,
    speculativeHit: Boolean((exactPermutation || canUseSuperset) && specPromise && !specState.error),
  });

  if (shouldAbstain) {
    specState.cancelled = true;
    callbacks.onAbstained({
      topScore: topRerankScore,
      reason: `Top rerank confidence (${topRerankScore.toFixed(3)}) fell below configured abstention threshold (${abstentionThreshold.toFixed(2)}).`,
    });
    return;
  }

  // Fast Path A: Exact 1-to-1 bijection between speculative pool and reranked Top-K ->
  // instant 0ms flush of buffered tokens + zero-latency live citation remapping.
  if (exactPermutation && specPromise && !specState.error) {
    const remapper = new StreamingCitationRemapper(exactPermutation);
    let emittedAny = false;

    for (let i = 0; i < specState.buffer.length; i++) {
      if (isAborted()) {
        specState.cancelled = true;
        return;
      }
      const mapped = remapper.push(specState.buffer[i]);
      if (mapped) {
        emittedAny = true;
        callbacks.onToken(mapped);
      }
    }
    specState.buffer.length = 0;

    specState.liveCallback = (delta: string) => {
      const mapped = remapper.push(delta);
      if (mapped) {
        emittedAny = true;
        callbacks.onToken(mapped);
      }
    };

    await specPromise;

    if (specState.error) {
      if (!emittedAny && !isAborted()) {
        const { systemInstruction, userPrompt } = buildCompactGroundedPromptsServer(
          query,
          rerankedTopK
        );
        await streamGenerateGroundedServer(
          systemInstruction,
          userPrompt,
          { onToken: callbacks.onToken, onUsage: callbacks.onUsage },
          isAborted,
          apiKeyOverride
        );
        return;
      }
      throw specState.error;
    }

    const tail = remapper.flush();
    if (tail && !isAborted()) {
      callbacks.onToken(tail);
    }
    callbacks.onUsage(specState.promptTokens, specState.completionTokens);
    return;
  }

  // Fast Path B: Superset speculation (fetchK > topK) -> await already-in-flight stream,
  // verify every citation maps strictly into reranked Top-K, and emit remapped output immediately.
  if (canUseSuperset && specPromise) {
    await specPromise;
    if (isAborted()) return;

    if (!specState.error) {
      const fullSpecText = specState.buffer.join('');
      const subsetMap = buildSubsetCitationMap(specIds, rerankedIds);
      const validated = remapAndValidateSupersetAnswer(fullSpecText, subsetMap);

      if (validated && !isAbstentionAnswer(validated)) {
        callbacks.onToken(validated);
        callbacks.onUsage(specState.promptTokens, specState.completionTokens);
        return;
      }
    }
  }

  // Speculative miss (e.g., dropped tail chunk was cited or speculative stream failed):
  // cancel speculative stream and generate cleanly from exact reranked Top-K.
  specState.cancelled = true;
  const { systemInstruction, userPrompt } = buildCompactGroundedPromptsServer(query, rerankedTopK);
  await streamGenerateGroundedServer(
    systemInstruction,
    userPrompt,
    { onToken: callbacks.onToken, onUsage: callbacks.onUsage },
    isAborted,
    apiKeyOverride
  );
}

export async function judgeGroundedAnswerServer(
  payload: {
    question: string;
    expectedAnswer: string;
    actualAnswer: string;
    isUnanswerable: boolean;
    abstained: boolean;
    chunks: Array<{ citationIndex: number; pageNumber: number; content: string }>;
  },
  apiKeyOverride?: string
): Promise<{
  groundednessScore: number;
  citationAccuracyScore: number;
  hasHallucinatedCitation: boolean;
  rationale: string;
}> {
  const { ai } = getAiClient(apiKeyOverride);

  const chunksBlock = payload.chunks
    .map((c) => `[${c.citationIndex}] (page ${c.pageNumber}): ${c.content.slice(0, 1200)}`)
    .join('\n\n');

  const prompt = [
    'You are an automated RAG Evaluation Judge. Evaluate strictly against the retrieved chunks.',
    'Rubric:',
    '- groundednessScore (0.0-1.0): Fraction of claims in ACTUAL_ANSWER fully supported by RETRIEVED_CHUNKS. If IS_UNANSWERABLE is true and the model answered instead of abstaining, score 0.0.',
    '- citationAccuracyScore (0.0-1.0): Whether inline citations [1], [2], etc. accurately point to the exact chunk containing the cited claim. If no citations are present when claims are made, score <= 0.2.',
    '- hasHallucinatedCitation (boolean): True if any [N] references a non-existent chunk index OR cites a chunk that does not support the claim.',
    '- rationale: Concise 1-sentence technical verdict.',
    '',
    `QUESTION: ${payload.question}`,
    `IS_UNANSWERABLE: ${payload.isUnanswerable}`,
    `MODEL_ABSTAINED: ${payload.abstained}`,
    `EXPECTED_ANSWER: ${payload.expectedAnswer}`,
    `ACTUAL_ANSWER: ${payload.actualAnswer}`,
    '',
    `RETRIEVED_CHUNKS:\n${chunksBlock || '(none)'}`,
  ].join('\n');

  const response = await withServerRetry(() =>
    ai.models.generateContent({
      model: GENERATION_MODEL,
      contents: prompt,
      config: {
        thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            groundednessScore: { type: Type.NUMBER },
            citationAccuracyScore: { type: Type.NUMBER },
            hasHallucinatedCitation: { type: Type.BOOLEAN },
            rationale: { type: Type.STRING },
          },
          required: [
            'groundednessScore',
            'citationAccuracyScore',
            'hasHallucinatedCitation',
            'rationale',
          ],
        },
      },
    })
  );

  const rawJson = (response.text ?? '{}').trim();
  const parsed = JSON.parse(rawJson) as {
    groundednessScore?: number;
    citationAccuracyScore?: number;
    hasHallucinatedCitation?: boolean;
    rationale?: string;
  };

  return {
    groundednessScore: Math.max(0, Math.min(1, Number(parsed.groundednessScore) || 0)),
    citationAccuracyScore: Math.max(0, Math.min(1, Number(parsed.citationAccuracyScore) || 0)),
    hasHallucinatedCitation: Boolean(parsed.hasHallucinatedCitation),
    rationale: String(parsed.rationale || 'Judged against retrieved chunks.').slice(0, 260),
  };
}

export async function generateDraftEvalCasesServer(
  payload: {
    documentTitle: string;
    chunks: Array<{ pageNumber: number; sectionHeader: string; content: string }>;
    targetCount: number;
  },
  apiKeyOverride?: string
): Promise<
  Array<{
    id: string;
    question: string;
    expected_answer: string;
    ground_truth_snippet: string;
    expected_page: number | null;
    is_unanswerable: boolean;
  }>
> {
  const { ai } = getAiClient(apiKeyOverride);
  const count = Math.max(1, payload.targetCount);
  const unanswerableCount = Math.max(1, Math.round(count * 0.2));
  const answerableCount = Math.max(1, count - unanswerableCount);

  const maxExcerpts = 36;
  const selectedChunks =
    payload.chunks.length <= maxExcerpts
      ? payload.chunks
      : Array.from({ length: maxExcerpts }, (_, idx) => {
          const pos = Math.floor((idx * (payload.chunks.length - 1)) / (maxExcerpts - 1));
          return payload.chunks[pos];
        });

  const excerpts = selectedChunks
    .map(
      (c, i) =>
        `Chunk ${i + 1} | Page ${c.pageNumber} | Section: ${c.sectionHeader}\n${c.content.slice(0, 900)}`
    )
    .join('\n\n---\n\n');

  const prompt = [
    `Generate a rigorous RAG evaluation dataset of exactly ${count} test cases for the document "${payload.documentTitle}".`,
    `- Create ${answerableCount} factual answerable questions whose answers are explicitly present in the passages below. For each answerable question, copy a verbatim 8-20 word excerpt from the passage into ground_truth_snippet and set expected_page to its integer page number.`,
    `- Create ${unanswerableCount} realistic unanswerable trap questions (is_unanswerable: true) about plausible adjacent details NOT mentioned anywhere in the document (e.g., pricing, unrelated regions, unstated dates). Set ground_truth_snippet to "" and expected_page to null for unanswerable traps.`,
    '',
    `DOCUMENT EXCERPTS:\n${excerpts}`,
  ].join('\n');

  const response = await withServerRetry(() =>
    ai.models.generateContent({
      model: GENERATION_MODEL,
      contents: prompt,
      config: {
        thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            cases: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  question: { type: Type.STRING },
                  expected_answer: { type: Type.STRING },
                  ground_truth_snippet: { type: Type.STRING },
                  expected_page: { type: Type.INTEGER, nullable: true },
                  is_unanswerable: { type: Type.BOOLEAN },
                },
                required: [
                  'question',
                  'expected_answer',
                  'ground_truth_snippet',
                  'is_unanswerable',
                ],
              },
            },
          },
          required: ['cases'],
        },
      },
    })
  );

  const rawJson = (response.text ?? '{"cases":[]}').trim();
  const parsed = JSON.parse(rawJson) as {
    cases?: Array<{
      question: string;
      expected_answer: string;
      ground_truth_snippet: string;
      expected_page?: number | null;
      is_unanswerable: boolean;
    }>;
  };

  return (parsed.cases ?? []).map((item, idx) => ({
    id: `gen_${String(idx + 1).padStart(3, '0')}`,
    question: String(item.question || '').trim(),
    expected_answer: String(item.expected_answer || '').trim(),
    ground_truth_snippet: item.is_unanswerable ? '' : String(item.ground_truth_snippet || '').trim(),
    expected_page:
      item.is_unanswerable || typeof item.expected_page !== 'number' || item.expected_page < 1
        ? null
        : Math.round(item.expected_page),
    is_unanswerable: Boolean(item.is_unanswerable),
  }));
}
