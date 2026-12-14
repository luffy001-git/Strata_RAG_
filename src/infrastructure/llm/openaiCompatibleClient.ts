import { ApiRequestError, withExponentialBackoff } from '../api/geminiClient';
import { AUTO_ROUTER_MODEL_ENTRY } from './presets';
import { consumeOpenAiSseStream } from './sseParser';
import type {
  ModelCatalogEntry,
  ModelExecutionStatus,
  ProviderProfile,
  RouterHealthProbeResult,
} from './types';
import {
  buildEndpointUrl,
  buildProviderAuthHeaders,
  detectCorsOrMixedContentDiagnostic,
  normalizeBaseUrl,
} from './urlUtils';

function parseExecutionStatus(raw: unknown): ModelExecutionStatus | undefined {
  if (raw === 'ready' || raw === 'exhausted' || raw === 'needsKey') {
    return raw;
  }
  if (typeof raw === 'string') {
    const normalized = raw.trim().toLowerCase();
    if (normalized === 'ready' || normalized === 'available' || normalized === 'ok') {
      return 'ready';
    }
    if (normalized === 'exhausted' || normalized === 'rate_limited' || normalized === 'quota_exceeded') {
      return 'exhausted';
    }
    if (normalized === 'needskey' || normalized === 'needs_key' || normalized === 'missing_key') {
      return 'needsKey';
    }
  }
  return undefined;
}

/**
 * Normalizes any OpenAI-compatible `/v1/models` payload (including FreeLLMAPI's
 * extended `execution_status` metadata) and guarantees `auto` is pinned at the top.
 */
export function normalizeModelCatalogResponse(payload: unknown): ModelCatalogEntry[] {
  const rawItems: unknown[] = Array.isArray(payload)
    ? payload
    : typeof payload === 'object' &&
        payload !== null &&
        'data' in payload &&
        Array.isArray((payload as { data: unknown }).data)
      ? ((payload as { data: unknown[] }).data)
      : [];

  const seen = new Set<string>();
  let autoEntry: ModelCatalogEntry = { ...AUTO_ROUTER_MODEL_ENTRY };
  const others: ModelCatalogEntry[] = [];

  for (const item of rawItems) {
    if (typeof item !== 'object' || item === null) continue;
    const record = item as Record<string, unknown>;
    const rawId = typeof record.id === 'string' ? record.id.trim() : '';
    if (!rawId) continue;

    const executionStatus = parseExecutionStatus(
      record.execution_status ?? record.executionStatus ?? record.status
    );
    const ownedBy =
      typeof record.owned_by === 'string'
        ? record.owned_by
        : typeof record.provider === 'string'
          ? record.provider
          : undefined;
    const contextLength =
      typeof record.context_length === 'number' && record.context_length > 0
        ? Math.round(record.context_length)
        : undefined;
    const supportsEmbeddings =
      /embed/i.test(rawId) ||
      record.type === 'embedding' ||
      (Array.isArray(record.capabilities) && record.capabilities.includes('embeddings'));

    if (rawId.toLowerCase() === 'auto') {
      autoEntry = {
        id: 'auto',
        label: 'auto (FreeLLMAPI Smart Routing)',
        ownedBy: ownedBy ?? 'freellmapi-router',
        executionStatus: executionStatus ?? 'ready',
        isAuto: true,
        contextLength,
      };
      continue;
    }

    if (seen.has(rawId)) continue;
    seen.add(rawId);

    others.push({
      id: rawId,
      label: typeof record.name === 'string' && record.name.trim() ? record.name.trim() : rawId,
      ownedBy,
      executionStatus,
      isAuto: false,
      contextLength,
      supportsEmbeddings,
    });
  }

  return [autoEntry, ...others];
}

function looksLikeHtmlBody(rawText: string): boolean {
  const head = rawText.trimStart().slice(0, 120).toLowerCase();
  return head.startsWith('<!doctype') || head.startsWith('<html') || head.startsWith('<head') || head.startsWith('<body');
}

function formatHtmlResponseError(endpoint: string, status: number, stage: 'models' | 'chat' | 'embeddings'): string {
  if (stage === 'embeddings') {
    return `Gateway at ${endpoint} returned an HTML page (HTTP ${status}) instead of JSON embeddings. Many chat routers (including FreeLLMAPI) do not expose POST /v1/embeddings or returned a web UI fallback. Switch the Embedding Model role to "Google Gemini Native (gemini-embedding-2)" in Model Router while keeping your router for Answer Generation.`;
  }
  return `Gateway at ${endpoint} returned an HTML page (HTTP ${status}) instead of JSON for ${stage}. Verify that the Base URL points to an OpenAI-compatible API endpoint (e.g. http://localhost:3001/v1) and that /router-proxy is only enabled in local dev.`;
}

function parseGatewayJson<T>(
  rawText: string,
  endpoint: string,
  status: number,
  stage: 'models' | 'chat' | 'embeddings'
): T {
  if (looksLikeHtmlBody(rawText)) {
    throw new ApiRequestError(formatHtmlResponseError(endpoint, status, stage), status || 502, false);
  }
  try {
    return (rawText ? JSON.parse(rawText) : {}) as T;
  } catch {
    throw new ApiRequestError(
      `Gateway at ${endpoint} returned invalid JSON (HTTP ${status}) during ${stage} stage.`,
      status || 502,
      false
    );
  }
}

function extractHttpErrorMessage(rawText: string, status: number): string {
  if (looksLikeHtmlBody(rawText)) {
    return `Upstream gateway returned an HTML page (HTTP ${status}) instead of a JSON API error.`;
  }
  try {
    const parsed = JSON.parse(rawText) as {
      error?: string | { message?: string };
      message?: string;
    };
    if (typeof parsed.error === 'string' && parsed.error.trim()) return parsed.error.trim();
    if (
      typeof parsed.error === 'object' &&
      parsed.error !== null &&
      typeof parsed.error.message === 'string' &&
      parsed.error.message.trim()
    ) {
      return parsed.error.message.trim();
    }
    if (typeof parsed.message === 'string' && parsed.message.trim()) return parsed.message.trim();
  } catch {
    // plain text body
  }
  return rawText.trim().slice(0, 240) || `Upstream gateway responded with HTTP ${status}`;
}

export async function fetchLiveModels(
  profile: ProviderProfile,
  apiKey?: string,
  signal?: AbortSignal
): Promise<{
  models: ModelCatalogEntry[];
  httpStatus: number;
  latencyMs: number;
  routedVia: string | null;
}> {
  const endpoint = buildEndpointUrl(profile.baseUrl, '/models', profile.useViteProxy);
  const start = performance.now();

  const { response, rawText } = await withExponentialBackoff(
    async () => {
      const res = await fetch(endpoint, {
        method: 'GET',
        headers: buildProviderAuthHeaders(profile, apiKey, false),
        signal,
      });
      const text = await res.text();
      if (!res.ok) {
        const msg = extractHttpErrorMessage(text, res.status);
        const retryable =
          res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504;
        throw new ApiRequestError(msg, res.status, retryable);
      }
      return { response: res, rawText: text };
    },
    { maxRetries: 2, baseDelayMs: 450, signal }
  );

  const latencyMs = Math.max(1, Math.round(performance.now() - start));
  const parsed = parseGatewayJson<unknown>(rawText, endpoint, response.status, 'models');

  return {
    models: normalizeModelCatalogResponse(parsed),
    httpStatus: response.status,
    latencyMs,
    routedVia: response.headers.get('x-routed-via') ?? response.headers.get('X-Routed-Via'),
  };
}

/**
 * Runs a real two-step connectivity & health probe:
 *  1) GET {baseUrl}/models
 *  2) Minimal 1-token POST {baseUrl}/chat/completions probe
 * Returns HTTP statuses, round-trip latency, discovered model count, `X-Routed-Via` header,
 * and actionable CORS / mixed-content diagnostics when blocked by browser security policies.
 */
export async function testRouterConnection(
  profile: ProviderProfile,
  apiKey?: string,
  signal?: AbortSignal
): Promise<RouterHealthProbeResult> {
  const checkedAt = new Date().toISOString();
  const totalStart = performance.now();

  let normalizedBaseUrl = '';
  let modelsUrl = '';
  let chatUrl = '';
  try {
    normalizedBaseUrl = profile.useViteProxy
      ? '/router-proxy/v1'
      : normalizeBaseUrl(profile.baseUrl);
    modelsUrl = buildEndpointUrl(profile.baseUrl, '/models', profile.useViteProxy);
    chatUrl = buildEndpointUrl(profile.baseUrl, '/chat/completions', profile.useViteProxy);
  } catch (err) {
    return {
      ok: false,
      checkedAt,
      normalizedBaseUrl: profile.baseUrl,
      effectiveEndpoint: profile.baseUrl,
      modelsHttpStatus: null,
      chatHttpStatus: null,
      modelsLatencyMs: null,
      chatLatencyMs: null,
      totalLatencyMs: Math.round(performance.now() - totalStart),
      discoveredModelCount: 0,
      routedVia: null,
      resolvedModel: null,
      errorMessage: err instanceof Error ? err.message : 'Invalid router URL.',
      diagnosticKind: 'network',
      diagnosticAction: 'Enter a valid http:// or https:// base URL (e.g. http://localhost:3001/v1).',
    };
  }

  // Step 1: GET /models
  let modelsHttpStatus: number | null = null;
  let modelsLatencyMs: number | null = null;
  let discoveredModelCount = 0;
  let routedVia: string | null = null;
  let probeModelId = profile.defaultChatModel?.trim() || 'auto';

  try {
    const t0 = performance.now();
    const res = await fetch(modelsUrl, {
      method: 'GET',
      headers: buildProviderAuthHeaders(profile, apiKey, false),
      signal,
    });
    modelsLatencyMs = Math.max(1, Math.round(performance.now() - t0));
    modelsHttpStatus = res.status;
    routedVia = res.headers.get('x-routed-via') ?? res.headers.get('X-Routed-Via') ?? routedVia;

    const text = await res.text();
    if (!res.ok) {
      const msg = extractHttpErrorMessage(text, res.status);
      return {
        ok: false,
        checkedAt,
        normalizedBaseUrl,
        effectiveEndpoint: modelsUrl,
        modelsHttpStatus,
        chatHttpStatus: null,
        modelsLatencyMs,
        chatLatencyMs: null,
        totalLatencyMs: Math.max(1, Math.round(performance.now() - totalStart)),
        discoveredModelCount: 0,
        routedVia,
        resolvedModel: null,
        errorMessage: `GET /models returned HTTP ${res.status}: ${msg}`,
        diagnosticKind: res.status === 401 || res.status === 403 ? 'auth' : res.status === 404 ? 'not_found' : 'upstream',
        diagnosticAction:
          res.status === 401 || res.status === 403
            ? 'Verify your Bearer API key or custom authentication headers.'
            : res.status === 404
              ? 'Check that your gateway serves OpenAI-compatible endpoints at /v1/models.'
              : 'Inspect your router logs for upstream errors.',
      };
    }

    if (looksLikeHtmlBody(text)) {
      return {
        ok: false,
        checkedAt,
        normalizedBaseUrl,
        effectiveEndpoint: modelsUrl,
        modelsHttpStatus,
        chatHttpStatus: null,
        modelsLatencyMs,
        chatLatencyMs: null,
        totalLatencyMs: Math.max(1, Math.round(performance.now() - totalStart)),
        discoveredModelCount: 0,
        routedVia,
        resolvedModel: null,
        errorMessage: formatHtmlResponseError(modelsUrl, res.status, 'models'),
        diagnosticKind: 'not_found',
        diagnosticAction:
          'Ensure the Base URL points to an OpenAI-compatible API server (not a web dashboard), and disable Vite /router-proxy if running outside local dev.',
      };
    }

    try {
      const parsed = text ? (JSON.parse(text) as unknown) : {};
      const catalog = normalizeModelCatalogResponse(parsed);
      discoveredModelCount = catalog.length;
      if (!probeModelId && catalog[0]) {
        probeModelId = catalog[0].id;
      }
    } catch {
      discoveredModelCount = 1;
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    const diag = detectCorsOrMixedContentDiagnostic(modelsUrl, err);
    return {
      ok: false,
      checkedAt,
      normalizedBaseUrl,
      effectiveEndpoint: modelsUrl,
      modelsHttpStatus: null,
      chatHttpStatus: null,
      modelsLatencyMs: null,
      chatLatencyMs: null,
      totalLatencyMs: Math.max(1, Math.round(performance.now() - totalStart)),
      discoveredModelCount: 0,
      routedVia: null,
      resolvedModel: null,
      errorMessage: diag.message,
      diagnosticKind: diag.kind,
      diagnosticAction: diag.action,
    };
  }

  // Step 2: Minimal 1-token chat completion probe
  try {
    const t1 = performance.now();
    const res = await fetch(chatUrl, {
      method: 'POST',
      headers: buildProviderAuthHeaders(profile, apiKey, true),
      body: JSON.stringify({
        model: probeModelId,
        messages: [{ role: 'user', content: 'ping' }],
        max_tokens: 1,
        temperature: 0,
        stream: false,
      }),
      signal,
    });
    const chatLatencyMs = Math.max(1, Math.round(performance.now() - t1));
    const chatHttpStatus = res.status;
    routedVia = res.headers.get('x-routed-via') ?? res.headers.get('X-Routed-Via') ?? routedVia;

    const text = await res.text();
    if (!res.ok) {
      const msg = extractHttpErrorMessage(text, res.status);
      return {
        ok: false,
        checkedAt,
        normalizedBaseUrl,
        effectiveEndpoint: chatUrl,
        modelsHttpStatus,
        chatHttpStatus,
        modelsLatencyMs,
        chatLatencyMs,
        totalLatencyMs: Math.max(1, Math.round(performance.now() - totalStart)),
        discoveredModelCount,
        routedVia,
        resolvedModel: null,
        errorMessage: `POST /chat/completions probe returned HTTP ${res.status}: ${msg}`,
        diagnosticKind: res.status === 401 || res.status === 403 ? 'auth' : 'upstream',
        diagnosticAction:
          res.status === 401 || res.status === 403
            ? 'Check that your Bearer token has chat completion permissions.'
            : 'Verify at least one upstream model is ready on your router (or select a specific model ID).',
      };
    }

    let resolvedModel: string | null = probeModelId;
    try {
      const parsed = JSON.parse(text) as { model?: unknown };
      if (typeof parsed.model === 'string' && parsed.model.trim()) {
        resolvedModel = parsed.model.trim();
      }
    } catch {
      // non-fatal
    }

    return {
      ok: true,
      checkedAt,
      normalizedBaseUrl,
      effectiveEndpoint: chatUrl,
      modelsHttpStatus,
      chatHttpStatus,
      modelsLatencyMs,
      chatLatencyMs,
      totalLatencyMs: Math.max(1, Math.round(performance.now() - totalStart)),
      discoveredModelCount,
      routedVia,
      resolvedModel,
      errorMessage: null,
      diagnosticKind: 'none',
      diagnosticAction: null,
    };
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    const diag = detectCorsOrMixedContentDiagnostic(chatUrl, err);
    return {
      ok: false,
      checkedAt,
      normalizedBaseUrl,
      effectiveEndpoint: chatUrl,
      modelsHttpStatus,
      chatHttpStatus: null,
      modelsLatencyMs,
      chatLatencyMs: null,
      totalLatencyMs: Math.max(1, Math.round(performance.now() - totalStart)),
      discoveredModelCount,
      routedVia,
      resolvedModel: null,
      errorMessage: diag.message,
      diagnosticKind: diag.kind,
      diagnosticAction: diag.action,
    };
  }
}

export interface OpenAiStreamChatResult {
  fullText: string;
  ttftMs: number;
  generateMs: number;
  promptTokens: number;
  completionTokens: number;
  resolvedModel: string | null;
  routedVia: string | null;
  switchedModels: string[];
}

export async function streamOpenAiChatCompletion(
  profile: ProviderProfile,
  apiKey: string | undefined,
  params: {
    model: string;
    systemInstruction: string;
    userPrompt: string;
    temperature?: number;
    maxTokens?: number;
  },
  callbacks: {
    onToken: (delta: string, accumulated: string) => void;
    onModelResolved?: (modelId: string) => void;
  },
  signal?: AbortSignal
): Promise<OpenAiStreamChatResult> {
  const endpoint = buildEndpointUrl(profile.baseUrl, '/chat/completions', profile.useViteProxy);
  const startTimeMs = performance.now();

  const response = await withExponentialBackoff(
    async () => {
      let res: Response;
      try {
        res = await fetch(endpoint, {
          method: 'POST',
          headers: buildProviderAuthHeaders(profile, apiKey, true),
          body: JSON.stringify({
            model: params.model,
            messages: [
              { role: 'system', content: params.systemInstruction },
              { role: 'user', content: params.userPrompt },
            ],
            temperature: params.temperature ?? 0.1,
            max_tokens: params.maxTokens ?? 1024,
            stream: true,
            stream_options: { include_usage: true },
          }),
          signal,
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') throw err;
        const diag = detectCorsOrMixedContentDiagnostic(endpoint, err);
        throw new ApiRequestError(`${diag.message} ${diag.action}`, 0, false);
      }

      if (!res.ok) {
        const rawText = await res.text();
        const msg = extractHttpErrorMessage(rawText, res.status);
        const retryable =
          res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504;
        throw new ApiRequestError(msg, res.status, retryable);
      }
      return res;
    },
    { maxRetries: 4, baseDelayMs: 500, signal }
  );

  const routedVia = response.headers.get('x-routed-via') ?? response.headers.get('X-Routed-Via');
  const contentType = response.headers.get('content-type') ?? '';

  // Guard against HTML fallback pages returned with HTTP 200
  if (contentType.includes('text/html')) {
    const htmlBody = await response.text();
    throw new ApiRequestError(
      formatHtmlResponseError(endpoint, response.status, 'chat') +
        (htmlBody ? '' : ''),
      response.status || 502,
      false
    );
  }

  // Graceful fallback if an upstream router ignores `stream: true` and returns JSON directly
  if (contentType.includes('application/json') || !response.body) {
    const rawText = await response.text();
    const raw = parseGatewayJson<{
      model?: string;
      choices?: Array<{ message?: { content?: string } }>;
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    }>(rawText, endpoint, response.status, 'chat');
    const content = raw.choices?.[0]?.message?.content ?? '';
    const elapsed = Math.max(1, Math.round(performance.now() - startTimeMs));
    if (content) callbacks.onToken(content, content);
    return {
      fullText: content,
      ttftMs: elapsed,
      generateMs: elapsed,
      promptTokens: raw.usage?.prompt_tokens ?? 0,
      completionTokens: raw.usage?.completion_tokens ?? 0,
      resolvedModel: raw.model ?? params.model,
      routedVia,
      switchedModels: raw.model ? [raw.model] : [],
    };
  }

  const summary = await consumeOpenAiSseStream(response.body, callbacks, {
    startTimeMs,
    signal,
  });

  return {
    fullText: summary.fullText,
    ttftMs: summary.ttftMs,
    generateMs: summary.generateMs,
    promptTokens: summary.promptTokens,
    completionTokens: summary.completionTokens,
    resolvedModel: summary.resolvedModel ?? params.model,
    routedVia,
    switchedModels: summary.switchedModels,
  };
}

export async function completeOpenAiJson<T>(
  profile: ProviderProfile,
  apiKey: string | undefined,
  params: {
    model: string;
    systemInstruction: string;
    userPrompt: string;
    temperature?: number;
    maxTokens?: number;
  },
  signal?: AbortSignal
): Promise<{
  data: T;
  promptTokens: number;
  completionTokens: number;
  resolvedModel: string | null;
  routedVia: string | null;
}> {
  const endpoint = buildEndpointUrl(profile.baseUrl, '/chat/completions', profile.useViteProxy);

  const { rawBody, routedVia } = await withExponentialBackoff(
    async () => {
      let res: Response;
      try {
        res = await fetch(endpoint, {
          method: 'POST',
          headers: buildProviderAuthHeaders(profile, apiKey, true),
          body: JSON.stringify({
            model: params.model,
            messages: [
              { role: 'system', content: params.systemInstruction },
              { role: 'user', content: params.userPrompt },
            ],
            temperature: params.temperature ?? 0,
            max_tokens: params.maxTokens ?? 1024,
            stream: false,
          }),
          signal,
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') throw err;
        const diag = detectCorsOrMixedContentDiagnostic(endpoint, err);
        throw new ApiRequestError(`${diag.message} ${diag.action}`, 0, false);
      }

      const text = await res.text();
      if (!res.ok) {
        const msg = extractHttpErrorMessage(text, res.status);
        const retryable =
          res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504;
        throw new ApiRequestError(msg, res.status, retryable);
      }
      return {
        rawBody: text,
        routedVia: res.headers.get('x-routed-via') ?? res.headers.get('X-Routed-Via'),
      };
    },
    { maxRetries: 4, baseDelayMs: 500, signal }
  );

  const envelope = parseGatewayJson<{
    model?: string;
    choices?: Array<{ message?: { content?: string } }>;
    usage?: { prompt_tokens?: number; completion_tokens?: number };
  }>(rawBody, endpoint, 200, 'chat');

  const content = (envelope.choices?.[0]?.message?.content ?? '').trim();
  const stripped = content
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();

  // Extract outermost JSON object or array if model added conversational preamble
  let jsonCandidate = stripped;
  const firstBrace = stripped.indexOf('{');
  const firstBracket = stripped.indexOf('[');
  const startIdx =
    firstBrace >= 0 && firstBracket >= 0
      ? Math.min(firstBrace, firstBracket)
      : Math.max(firstBrace, firstBracket);
  if (startIdx > 0) {
    jsonCandidate = stripped.slice(startIdx);
  }
  const endChar = jsonCandidate.startsWith('[') ? ']' : '}';
  const endIdx = jsonCandidate.lastIndexOf(endChar);
  if (endIdx > 0) {
    jsonCandidate = jsonCandidate.slice(0, endIdx + 1);
  }

  let parsedData: T;
  try {
    parsedData = JSON.parse(jsonCandidate) as T;
  } catch {
    throw new ApiRequestError(
      `Router model "${envelope.model ?? params.model}" returned invalid JSON for structured stage.`,
      502,
      false
    );
  }

  return {
    data: parsedData,
    promptTokens: envelope.usage?.prompt_tokens ?? 0,
    completionTokens: envelope.usage?.completion_tokens ?? 0,
    resolvedModel: envelope.model ?? params.model,
    routedVia,
  };
}

export async function embedOpenAiTexts(
  profile: ProviderProfile,
  apiKey: string | undefined,
  model: string,
  texts: string[],
  signal?: AbortSignal
): Promise<{
  embeddings: number[][];
  dimensions: number;
  totalTokens: number;
  routedVia: string | null;
}> {
  if (texts.length === 0) {
    return { embeddings: [], dimensions: 0, totalTokens: 0, routedVia: null };
  }

  const endpoint = buildEndpointUrl(profile.baseUrl, '/embeddings', profile.useViteProxy);

  const { rawBody, routedVia } = await withExponentialBackoff(
    async () => {
      let res: Response;
      try {
        res = await fetch(endpoint, {
          method: 'POST',
          headers: buildProviderAuthHeaders(profile, apiKey, true),
          body: JSON.stringify({
            model,
            input: texts,
          }),
          signal,
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') throw err;
        const diag = detectCorsOrMixedContentDiagnostic(endpoint, err);
        throw new ApiRequestError(`${diag.message} ${diag.action}`, 0, false);
      }

      const text = await res.text();
      if (!res.ok) {
        const msg = extractHttpErrorMessage(text, res.status);
        const retryable =
          res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504;
        throw new ApiRequestError(msg, res.status, retryable);
      }
      return {
        rawBody: text,
        routedVia: res.headers.get('x-routed-via') ?? res.headers.get('X-Routed-Via'),
      };
    },
    { maxRetries: 4, baseDelayMs: 500, signal }
  );

  const parsed = parseGatewayJson<{
    data?: Array<{ index?: number; embedding?: number[] }>;
    usage?: { total_tokens?: number; prompt_tokens?: number };
  }>(rawBody, endpoint, 200, 'embeddings');

  if (!Array.isArray(parsed.data) || parsed.data.length !== texts.length) {
    throw new ApiRequestError(
      `Router /embeddings returned ${parsed.data?.length ?? 0} vectors for ${texts.length} inputs.`,
      502,
      false
    );
  }

  const sorted = [...parsed.data].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
  const embeddings = sorted.map((item) => item.embedding ?? []);
  const dimensions = embeddings[0]?.length ?? 0;

  if (dimensions <= 0) {
    throw new ApiRequestError('Router /embeddings returned empty vectors.', 502, false);
  }

  return {
    embeddings,
    dimensions,
    totalTokens: parsed.usage?.total_tokens ?? parsed.usage?.prompt_tokens ?? 0,
    routedVia,
  };
}
