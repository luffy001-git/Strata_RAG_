import { z } from 'zod';
import { LruCache } from '../../core/rag/structures';
import {
  EvalCaseSchema,
  JudgeVerdictSchema,
  RerankResponseSchema,
  type EvalCase,
  type JudgeVerdict,
  type RerankResponse,
  type RetrievedChunk,
} from '../../domain/schemas';

// Bounded O(1) client LRU caches: 128 x 768-dim Float32Array <= 390 KB RAM
const clientQueryEmbedCache = new LruCache<string, Float32Array>(128, 15 * 60 * 1000);
const clientRerankCache = new LruCache<string, RerankResponse>(128, 15 * 60 * 1000);

// Opaque server-issued session token held strictly in memory (raw API keys never live in browser storage)
let activeKeySessionToken: string | null = null;

function buildApiHeaders(includeJsonContentType = true): Record<string, string> {
  const headers: Record<string, string> = {
    'X-Requested-With': 'StrataRAG',
  };
  if (includeJsonContentType) {
    headers['Content-Type'] = 'application/json';
  }
  if (activeKeySessionToken) {
    headers['Authorization'] = `Bearer ${activeKeySessionToken}`;
  }
  return headers;
}

export function clearClientGeminiCaches(): void {
  clientQueryEmbedCache.clear();
  clientRerankCache.clear();
}

export const ApiKeyStatusSchema = z.object({
  mode: z.enum(['custom', 'server_default', 'unconfigured']),
  hasServerDefault: z.boolean(),
  customKeyHint: z.string().nullable(),
  updatedAt: z.string().nullable(),
});

export type ApiKeyStatus = z.infer<typeof ApiKeyStatusSchema>;

const SaveApiKeyResponseSchema = ApiKeyStatusSchema.extend({
  ok: z.literal(true),
  sessionToken: z.string().min(1),
  latencyMs: z.number().nonnegative(),
});

const DeleteApiKeyResponseSchema = ApiKeyStatusSchema.extend({
  ok: z.literal(true),
});

function isHtmlResponseText(raw: string): boolean {
  const head = raw.trimStart().slice(0, 120).toLowerCase();
  return head.startsWith('<!doctype') || head.startsWith('<html');
}

export async function getApiKeyStatus(signal?: AbortSignal): Promise<ApiKeyStatus> {
  const response = await fetch('/api/gemini/key-status', {
    method: 'GET',
    headers: buildApiHeaders(false),
    credentials: 'same-origin',
    signal,
  });
  const rawText = await response.text();
  if (isHtmlResponseText(rawText)) {
    throw new ApiRequestError(
      'Backend API server is unavailable (received HTML instead of JSON from /api/gemini/key-status).',
      response.status || 502,
      false
    );
  }
  let body: unknown = null;
  try {
    body = rawText ? JSON.parse(rawText) : null;
  } catch {
    throw new ApiRequestError('Invalid JSON response from /api/gemini/key-status.', response.status || 502, false);
  }
  if (!response.ok) {
    throw new ApiRequestError('Failed to check API key status.', response.status, false);
  }
  return ApiKeyStatusSchema.parse(body);
}

export async function saveCustomApiKey(
  apiKey: string,
  signal?: AbortSignal
): Promise<ApiKeyStatus & { latencyMs: number }> {
  const response = await fetch('/api/gemini/key', {
    method: 'POST',
    headers: buildApiHeaders(true),
    credentials: 'same-origin',
    body: JSON.stringify({ apiKey }),
    signal,
  });

  const rawText = await response.text();
  let parsedBody: unknown = null;
  try {
    parsedBody = rawText ? JSON.parse(rawText) : null;
  } catch {
    parsedBody = { error: rawText || `HTTP ${response.status}` };
  }

  if (!response.ok) {
    const message =
      typeof parsedBody === 'object' &&
      parsedBody !== null &&
      'error' in parsedBody &&
      typeof (parsedBody as { error: unknown }).error === 'string'
        ? (parsedBody as { error: string }).error
        : `Key verification failed with HTTP ${response.status}`;
    throw new ApiRequestError(message, response.status, false);
  }

  const data = SaveApiKeyResponseSchema.parse(parsedBody);
  activeKeySessionToken = data.sessionToken;
  clearClientGeminiCaches();
  return {
    mode: data.mode,
    hasServerDefault: data.hasServerDefault,
    customKeyHint: data.customKeyHint,
    updatedAt: data.updatedAt,
    latencyMs: data.latencyMs,
  };
}

export async function clearCustomApiKey(signal?: AbortSignal): Promise<ApiKeyStatus> {
  const response = await fetch('/api/gemini/key', {
    method: 'DELETE',
    headers: buildApiHeaders(false),
    credentials: 'same-origin',
    signal,
  });

  const rawText = await response.text();
  let parsedBody: unknown = null;
  try {
    parsedBody = rawText ? JSON.parse(rawText) : null;
  } catch {
    parsedBody = { error: rawText || `HTTP ${response.status}` };
  }

  if (!response.ok) {
    const message =
      typeof parsedBody === 'object' &&
      parsedBody !== null &&
      'error' in parsedBody &&
      typeof (parsedBody as { error: unknown }).error === 'string'
        ? (parsedBody as { error: string }).error
        : `Failed to clear custom API key (HTTP ${response.status})`;
    throw new ApiRequestError(message, response.status, false);
  }

  const data = DeleteApiKeyResponseSchema.parse(parsedBody);
  activeKeySessionToken = null;
  clearClientGeminiCaches();
  return {
    mode: data.mode,
    hasServerDefault: data.hasServerDefault,
    customKeyHint: data.customKeyHint,
    updatedAt: data.updatedAt,
  };
}

export class ApiRequestError extends Error {
  readonly status: number;
  readonly retryable: boolean;

  constructor(message: string, status: number, retryable = false) {
    super(message);
    this.name = 'ApiRequestError';
    this.status = status;
    this.retryable = retryable;
  }
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Operation aborted', 'AbortError'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Operation aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export async function withExponentialBackoff<T>(
  operation: () => Promise<T>,
  options: { maxRetries?: number; baseDelayMs?: number; signal?: AbortSignal } = {}
): Promise<T> {
  const maxRetries = options.maxRetries ?? 4;
  const baseDelayMs = options.baseDelayMs ?? 600;

  let attempt = 0;
  while (true) {
    if (options.signal?.aborted) {
      throw new DOMException('Operation aborted', 'AbortError');
    }
    try {
      return await operation();
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw err;
      }
      const isRetryable =
        (err instanceof ApiRequestError && err.retryable) ||
        (err instanceof TypeError && err.message.toLowerCase().includes('fetch'));

      if (!isRetryable || attempt >= maxRetries) {
        throw err;
      }

      const jitter = Math.random() * 250;
      const delay = baseDelayMs * Math.pow(2, attempt) + jitter;
      attempt += 1;
      await sleepWithAbort(delay, options.signal);
    }
  }
}

async function postJson<T>(
  url: string,
  payload: unknown,
  schema: z.ZodType<T>,
  signal?: AbortSignal
): Promise<T> {
  return withExponentialBackoff(
    async () => {
      const response = await fetch(url, {
        method: 'POST',
        headers: buildApiHeaders(true),
        credentials: 'same-origin',
        body: JSON.stringify(payload),
        signal,
      });

      const rawText = await response.text();
      const htmlBody = isHtmlResponseText(rawText);
      let parsedBody: unknown = null;
      if (!htmlBody) {
        try {
          parsedBody = rawText ? JSON.parse(rawText) : null;
        } catch {
          parsedBody = { error: rawText || `HTTP ${response.status}` };
        }
      }

      if (!response.ok) {
        const message = htmlBody
          ? `Server proxy returned HTML error page (HTTP ${response.status}) for ${url}. Retry or check server logs.`
          : typeof parsedBody === 'object' &&
              parsedBody !== null &&
              'error' in parsedBody &&
              typeof (parsedBody as { error: unknown }).error === 'string'
            ? (parsedBody as { error: string }).error
            : `Request to ${url} failed with HTTP ${response.status}`;

        const retryable = response.status === 429 || response.status === 502 || response.status === 503 || response.status === 504;
        throw new ApiRequestError(message, response.status, retryable);
      }

      if (htmlBody) {
        throw new ApiRequestError(
          `Expected JSON from ${url} but received an HTML page (HTTP ${response.status}). Ensure the backend API server is running.`,
          502,
          false
        );
      }

      const validated = schema.safeParse(parsedBody);
      if (!validated.success) {
        throw new ApiRequestError(
          `Invalid server response schema from ${url}: ${validated.error.issues[0]?.message ?? 'Validation failed'}`,
          500,
          false
        );
      }
      return validated.data;
    },
    { signal }
  );
}

const EmbedResponseSchema = z.object({
  embeddings: z.array(z.array(z.number())),
  dimensions: z.number().int().positive(),
  tokenCount: z.number().int().nonnegative(),
});

export interface BatchEmbedOptions {
  batchSize?: number;
  concurrency?: number;
  signal?: AbortSignal;
  onBatchComplete?: (completedBatches: number, totalBatches: number) => void;
}

export async function embedTextsBatched(
  texts: string[],
  options: BatchEmbedOptions = {}
): Promise<{ embeddings: number[][]; totalTokens: number }> {
  if (texts.length === 0) {
    return { embeddings: [], totalTokens: 0 };
  }

  // O(1) client LRU hit for single-query embeddings avoids HTTP RTT completely
  if (texts.length === 1) {
    const cacheKey = texts[0].trim();
    const cached = clientQueryEmbedCache.get(cacheKey);
    if (cached) {
      return { embeddings: [Array.from(cached)], totalTokens: 0 };
    }
    const data = await postJson(
      '/api/gemini/embed',
      { texts },
      EmbedResponseSchema,
      options.signal
    );
    if (data.embeddings.length !== 1) {
      throw new ApiRequestError(
        `Embedding count mismatch: expected 1, received ${data.embeddings.length}`,
        500,
        false
      );
    }
    clientQueryEmbedCache.set(cacheKey, Float32Array.from(data.embeddings[0]));
    options.onBatchComplete?.(1, 1);
    return { embeddings: data.embeddings, totalTokens: data.tokenCount };
  }

  const batchSize = options.batchSize ?? 16;
  const concurrency = Math.max(1, Math.min(options.concurrency ?? 3, 5));

  const batches: Array<{ index: number; items: string[] }> = [];
  for (let i = 0; i < texts.length; i += batchSize) {
    batches.push({ index: batches.length, items: texts.slice(i, i + batchSize) });
  }

  const results: number[][][] = new Array(batches.length);
  let totalTokens = 0;
  let completedBatches = 0;
  let nextBatchCursor = 0;

  async function worker(): Promise<void> {
    while (nextBatchCursor < batches.length) {
      if (options.signal?.aborted) {
        throw new DOMException('Embedding cancelled', 'AbortError');
      }
      const current = batches[nextBatchCursor];
      nextBatchCursor += 1;

      const data = await postJson(
        '/api/gemini/embed',
        { texts: current.items },
        EmbedResponseSchema,
        options.signal
      );

      if (data.embeddings.length !== current.items.length) {
        throw new ApiRequestError(
          `Embedding count mismatch: expected ${current.items.length}, received ${data.embeddings.length}`,
          500,
          false
        );
      }

      results[current.index] = data.embeddings;
      totalTokens += data.tokenCount;
      completedBatches += 1;
      options.onBatchComplete?.(completedBatches, batches.length);
    }
  }

  const workerCount = Math.min(concurrency, batches.length);
  await Promise.all(Array.from({ length: workerCount }, () => worker()));

  return {
    embeddings: results.flat(),
    totalTokens,
  };
}

export async function rerankCandidates(
  query: string,
  candidates: RetrievedChunk[],
  signal?: AbortSignal
): Promise<RerankResponse> {
  const cacheKey = `${query.trim().toLowerCase()}::${candidates.map((c) => c.chunkId).join(',')}`;
  const cached = clientRerankCache.get(cacheKey);
  if (cached) {
    return {
      scores: cached.scores,
      usage: { promptTokens: 0, completionTokens: 0 },
    };
  }

  const response = await postJson(
    '/api/gemini/rerank',
    {
      query,
      candidates: candidates.map((c) => ({
        chunkId: c.chunkId,
        sectionHeader: c.sectionHeader,
        pageNumber: c.pageNumber,
        content: c.content,
      })),
    },
    RerankResponseSchema,
    signal
  );

  clientRerankCache.set(cacheKey, response);
  return response;
}

export interface StreamGenerationResult {
  fullText: string;
  ttftMs: number;
  generateMs: number;
  promptTokens: number;
  completionTokens: number;
}

export async function streamGroundedGeneration(
  systemInstruction: string,
  userPrompt: string,
  onToken: (delta: string, accumulated: string) => void,
  signal?: AbortSignal
): Promise<StreamGenerationResult> {
  const startTime = performance.now();
  let ttftMs = 0;
  let fullText = '';
  let promptTokens = 0;
  let completionTokens = 0;

  const response = await withExponentialBackoff(
    async () => {
      const res = await fetch('/api/gemini/generate', {
        method: 'POST',
        headers: buildApiHeaders(true),
        credentials: 'same-origin',
        body: JSON.stringify({ systemInstruction, userPrompt }),
        signal,
      });
      if (!res.ok) {
        const bodyText = await res.text();
        let message = `Generation failed with HTTP ${res.status}`;
        try {
          const parsed = JSON.parse(bodyText) as { error?: string };
          if (parsed.error) message = parsed.error;
        } catch {
          if (bodyText) message = bodyText;
        }
        const retryable = res.status === 429 || res.status === 502 || res.status === 503;
        throw new ApiRequestError(message, res.status, retryable);
      }
      return res;
    },
    { signal }
  );

  if (!response.body) {
    throw new ApiRequestError('Streaming response body was empty.', 500, false);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const processFrame = (frame: string): void => {
    const lines = frame.split('\n');
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    const parsed = JSON.parse(rawData) as Record<string, unknown>;

    if (eventName === 'token' && typeof parsed.text === 'string') {
      if (ttftMs === 0) {
        ttftMs = Math.round(performance.now() - startTime);
      }
      fullText += parsed.text;
      onToken(parsed.text, fullText);
    } else if (eventName === 'usage') {
      if (typeof parsed.promptTokens === 'number') promptTokens = parsed.promptTokens;
      if (typeof parsed.completionTokens === 'number') completionTokens = parsed.completionTokens;
    } else if (eventName === 'error') {
      const msg = typeof parsed.error === 'string' ? parsed.error : 'Streaming generation error';
      throw new ApiRequestError(msg, 500, false);
    }
  };

  while (true) {
    if (signal?.aborted) {
      await reader.cancel();
      throw new DOMException('Generation aborted', 'AbortError');
    }
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let separatorIdx = buffer.indexOf('\n\n');
    while (separatorIdx !== -1) {
      const frame = buffer.slice(0, separatorIdx).trim();
      buffer = buffer.slice(separatorIdx + 2);
      if (frame) processFrame(frame);
      separatorIdx = buffer.indexOf('\n\n');
    }
  }

  if (buffer.trim()) {
    processFrame(buffer.trim());
  }

  const generateMs = Math.round(performance.now() - startTime);
  if (ttftMs === 0) ttftMs = generateMs;

  return {
    fullText,
    ttftMs,
    generateMs,
    promptTokens,
    completionTokens,
  };
}

export interface StreamRerankAndGenerateResult {
  scores: Array<{ chunkId: string; score: number; rationale: string }> | null;
  rerankMs: number;
  rerankPromptTokens: number;
  rerankCompletionTokens: number;
  speculativeHit: boolean;
  abstained: boolean;
  abstentionReason: string | null;
  topScore: number | null;
  fullText: string;
  ttftMs: number;
  generateMs: number;
  genPromptTokens: number;
  genCompletionTokens: number;
}

export async function streamRerankAndGenerate(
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
): Promise<StreamRerankAndGenerateResult> {
  const startTime = performance.now();
  let genOriginTime = startTime;
  let rerankMs = 0;
  let rerankPromptTokens = 0;
  let rerankCompletionTokens = 0;
  let speculativeHit = false;
  let scores: Array<{ chunkId: string; score: number; rationale: string }> | null = null;
  let abstained = false;
  let abstentionReason: string | null = null;
  let topScore: number | null = null;
  let ttftMs = 0;
  let receivedFirstToken = false;
  let fullText = '';
  let genPromptTokens = 0;
  let genCompletionTokens = 0;

  const response = await withExponentialBackoff(
    async () => {
      const res = await fetch('/api/gemini/rerank-and-stream', {
        method: 'POST',
        headers: buildApiHeaders(true),
        credentials: 'same-origin',
        body: JSON.stringify({
          query: payload.query,
          topK: payload.topK,
          abstentionThreshold: payload.abstentionThreshold,
          useReranker: payload.useReranker,
          candidates: payload.candidates.map((c) => ({
            chunkId: c.chunkId,
            sectionHeader: c.sectionHeader,
            pageNumber: c.pageNumber,
            content: c.content,
            effectiveScore: c.effectiveScore,
          })),
        }),
        signal,
      });
      if (!res.ok) {
        const bodyText = await res.text();
        let message = `Pipeline failed with HTTP ${res.status}`;
        try {
          const parsed = JSON.parse(bodyText) as { error?: string };
          if (parsed.error) message = parsed.error;
        } catch {
          if (bodyText) message = bodyText;
        }
        const retryable = res.status === 429 || res.status === 502 || res.status === 503;
        throw new ApiRequestError(message, res.status, retryable);
      }
      return res;
    },
    { signal }
  );

  if (!response.body) {
    throw new ApiRequestError('Streaming response body was empty.', 500, false);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const processFrame = (frame: string): void => {
    const lines = frame.split('\n');
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const parsed = JSON.parse(dataLines.join('\n')) as Record<string, unknown>;

    if (eventName === 'reranked') {
      genOriginTime = performance.now();
      rerankMs =
        typeof parsed.rerankMs === 'number'
          ? parsed.rerankMs
          : Math.round(genOriginTime - startTime);
      rerankPromptTokens =
        typeof parsed.rerankPromptTokens === 'number' ? parsed.rerankPromptTokens : 0;
      rerankCompletionTokens =
        typeof parsed.rerankCompletionTokens === 'number' ? parsed.rerankCompletionTokens : 0;
      speculativeHit = Boolean(parsed.speculativeHit);
      if (Array.isArray(parsed.scores)) {
        const validated = RerankResponseSchema.safeParse({ scores: parsed.scores });
        if (validated.success) {
          scores = validated.data.scores;
          callbacks.onReranked?.(validated.data.scores);
        }
      }
    } else if (eventName === 'abstained') {
      abstained = true;
      abstentionReason =
        typeof parsed.reason === 'string'
          ? parsed.reason
          : 'Top confidence fell below abstention threshold.';
      topScore = typeof parsed.topScore === 'number' ? parsed.topScore : 0;
    } else if (eventName === 'token' && typeof parsed.text === 'string') {
      if (!receivedFirstToken) {
        receivedFirstToken = true;
        const deltaMs = Math.max(0, performance.now() - genOriginTime);
        ttftMs = deltaMs < 10 ? Number(deltaMs.toFixed(1)) : Math.round(deltaMs);
      }
      fullText += parsed.text;
      callbacks.onToken?.(parsed.text, fullText);
    } else if (eventName === 'usage') {
      if (typeof parsed.promptTokens === 'number') genPromptTokens = parsed.promptTokens;
      if (typeof parsed.completionTokens === 'number') genCompletionTokens = parsed.completionTokens;
    } else if (eventName === 'error') {
      const msg = typeof parsed.error === 'string' ? parsed.error : 'Pipeline streaming error';
      throw new ApiRequestError(msg, 500, false);
    }
  };

  while (true) {
    if (signal?.aborted) {
      await reader.cancel();
      throw new DOMException('Generation aborted', 'AbortError');
    }
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let separatorIdx = buffer.indexOf('\n\n');
    while (separatorIdx !== -1) {
      const frame = buffer.slice(0, separatorIdx).trim();
      buffer = buffer.slice(separatorIdx + 2);
      if (frame) processFrame(frame);
      separatorIdx = buffer.indexOf('\n\n');
    }
  }

  if (buffer.trim()) {
    processFrame(buffer.trim());
  }

  const generateMs = abstained ? 0 : Math.max(0, Math.round(performance.now() - genOriginTime));
  if (!abstained && !receivedFirstToken) {
    ttftMs = generateMs;
  }

  return {
    scores,
    rerankMs,
    rerankPromptTokens,
    rerankCompletionTokens,
    speculativeHit,
    abstained,
    abstentionReason,
    topScore,
    fullText,
    ttftMs,
    generateMs,
    genPromptTokens,
    genCompletionTokens,
  };
}

export async function judgeGroundedAnswer(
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
  return postJson('/api/gemini/judge', payload, JudgeVerdictSchema, signal);
}

const GenerateEvalCasesResponseSchema = z.object({
  cases: z.array(EvalCaseSchema),
});

export async function generateDraftEvalDataset(
  payload: {
    documentTitle: string;
    chunks: Array<{ pageNumber: number; sectionHeader: string; content: string }>;
    targetCount: number;
  },
  signal?: AbortSignal
): Promise<EvalCase[]> {
  const result = await postJson(
    '/api/gemini/generate-eval-cases',
    payload,
    GenerateEvalCasesResponseSchema,
    signal
  );
  return result.cases;
}
