import type { CustomHeader, ProviderProfile } from './types';

const DISALLOWED_HEADER_NAMES = new Set([
  'host',
  'content-length',
  'origin',
  'referer',
  'cookie',
  'sec-fetch-mode',
  'sec-fetch-site',
  'sec-fetch-dest',
]);

/**
 * Normalizes an OpenAI-compatible gateway base URL so endpoint concatenation
 * (`{baseUrl}/models`, `{baseUrl}/chat/completions`, `{baseUrl}/embeddings`)
 * never 404s due to trailing slashes or duplicate `/v1` segments.
 *
 * Examples:
 *  - "http://localhost:3001"           -> "http://localhost:3001/v1"
 *  - "http://localhost:3001/"          -> "http://localhost:3001/v1"
 *  - "http://localhost:3001/v1/"       -> "http://localhost:3001/v1"
 *  - "http://localhost:3001/v1/v1/"    -> "http://localhost:3001/v1"
 *  - "https://openrouter.ai/api/v1/"   -> "https://openrouter.ai/api/v1"
 *  - "/router-proxy/v1/"               -> "/router-proxy/v1"
 */
export function normalizeBaseUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim();
  if (!trimmed) return '';

  // Support local relative proxy path (e.g., /router-proxy or /router-proxy/v1)
  if (trimmed.startsWith('/')) {
    let pathOnly = trimmed.replace(/[?#].*$/, '').replace(/\/+$/, '');
    pathOnly = pathOnly.replace(/(?:\/v1)+$/i, '/v1');
    if (!/\/v1$/i.test(pathOnly)) {
      pathOnly = `${pathOnly}/v1`;
    }
    return pathOnly;
  }

  const hasExplicitScheme = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(trimmed);
  const withScheme = hasExplicitScheme ? trimmed : `https://${trimmed}`;
  let parsed: URL;
  try {
    parsed = new URL(withScheme);
  } catch {
    throw new Error(`Invalid router base URL: "${rawUrl}"`);
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported URL protocol "${parsed.protocol}". Use http:// or https://.`);
  }

  // Strip trailing slashes, strip accidental endpoint suffixes, collapse duplicate /v1 segments
  let cleanPath = parsed.pathname.replace(/\/+$/, '');
  cleanPath = cleanPath.replace(/\/(?:chat\/completions|embeddings|models)$/i, '');
  cleanPath = cleanPath.replace(/(?:\/v1)+$/i, '/v1');

  if (!/\/v1$/i.test(cleanPath)) {
    cleanPath = `${cleanPath}/v1`;
  }

  return `${parsed.origin}${cleanPath}`;
}

export function buildEndpointUrl(
  baseUrl: string,
  endpoint: '/models' | '/chat/completions' | '/embeddings',
  useViteProxy = false
): string {
  if (useViteProxy) {
    return `/router-proxy/v1${endpoint}`;
  }
  const normalized = normalizeBaseUrl(baseUrl);
  if (!normalized) {
    throw new Error('Router base URL is required.');
  }
  return `${normalized}${endpoint}`;
}

export function isLocalhostUrl(rawUrl: string): boolean {
  const trimmed = rawUrl.trim();
  if (!trimmed || trimmed.startsWith('/')) return false;
  try {
    const parsed = new URL(/^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`);
    const host = parsed.hostname.toLowerCase();
    return host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
  } catch {
    return false;
  }
}

export function isMixedContentRequest(targetUrl: string, pageProtocol?: string): boolean {
  const protocol =
    pageProtocol ?? (typeof window !== 'undefined' ? window.location.protocol : 'http:');
  if (protocol !== 'https:') return false;
  return targetUrl.trim().toLowerCase().startsWith('http://');
}

export function detectCorsOrMixedContentDiagnostic(
  targetUrl: string,
  error: unknown,
  pageProtocol?: string
): {
  kind: 'cors_or_mixed_content' | 'network';
  message: string;
  action: string;
} {
  const rawMessage = error instanceof Error ? error.message : String(error);
  const mixed = isMixedContentRequest(targetUrl, pageProtocol);
  const local = isLocalhostUrl(targetUrl);

  if (mixed && local) {
    return {
      kind: 'cors_or_mixed_content',
      message: `Mixed-content browser block: this HTTPS page cannot call plain HTTP local router (${targetUrl}).`,
      action:
        'Run Strata RAG locally via `npm run dev` (or enable the Vite `/router-proxy` toggle below), or expose FreeLLMAPI over HTTPS via Cloudflare Tunnel / ngrok with CORS enabled (`Access-Control-Allow-Origin`).',
    };
  }

  if (mixed) {
    return {
      kind: 'cors_or_mixed_content',
      message: `Blocked mixed-content request from HTTPS page to HTTP endpoint (${targetUrl}).`,
      action:
        'Use an `https://` router URL (e.g., Cloudflare Tunnel, ngrok, OpenRouter, or LiteLLM behind TLS) or run locally via `npm run dev`.',
    };
  }

  const looksLikeCorsOrNetwork =
    error instanceof TypeError ||
    /failed to fetch|networkerror|load failed|cors/i.test(rawMessage);

  if (looksLikeCorsOrNetwork && local) {
    return {
      kind: 'cors_or_mixed_content',
      message: `Could not reach local router at ${targetUrl} (blocked by browser CORS or server not listening).`,
      action:
        'Confirm FreeLLMAPI is running locally, enable CORS (`Access-Control-Allow-Origin` + `Access-Control-Expose-Headers: X-Routed-Via`), or enable the Vite `/router-proxy` toggle when running `npm run dev`.',
    };
  }

  if (looksLikeCorsOrNetwork) {
    return {
      kind: 'cors_or_mixed_content',
      message: `Browser blocked the request to ${targetUrl} (CORS preflight failure or unreachable host).`,
      action:
        'Verify the router URL is reachable and returns CORS headers (`Access-Control-Allow-Origin`, `Access-Control-Allow-Headers: Authorization, Content-Type`, `Access-Control-Expose-Headers: X-Routed-Via`).',
    };
  }

  return {
    kind: 'network',
    message: rawMessage || `Network request to ${targetUrl} failed.`,
    action: 'Check the base URL, network connectivity, and gateway logs.',
  };
}

export function sanitizeCustomHeaders(headers: ReadonlyArray<CustomHeader>): Record<string, string> {
  const result: Record<string, string> = {};
  for (const entry of headers) {
    const key = entry.key.trim();
    const value = entry.value.trim();
    if (!key || !value) continue;
    if (!/^[a-zA-Z0-9-]+$/.test(key)) continue;
    if (DISALLOWED_HEADER_NAMES.has(key.toLowerCase())) continue;
    if (key.toLowerCase() === 'authorization') continue;
    result[key] = value;
  }
  return result;
}

export function buildProviderAuthHeaders(
  profile: ProviderProfile,
  apiKey: string | undefined,
  includeJsonContentType = true
): Record<string, string> {
  const headers: Record<string, string> = {
    ...sanitizeCustomHeaders(profile.customHeaders),
  };
  if (includeJsonContentType) {
    headers['Content-Type'] = 'application/json';
  }
  const trimmedKey = apiKey?.trim();
  if (trimmedKey) {
    headers['Authorization'] = `Bearer ${trimmedKey}`;
  }
  return headers;
}
