import assert from 'node:assert/strict';
import test from 'node:test';
import { checkEmbeddingCompatibility, createEmbeddingLock } from './dimensionLock';
import {
  embedOpenAiTexts,
  normalizeModelCatalogResponse,
  testRouterConnection,
} from './openaiCompatibleClient';
import { BUILTIN_PROVIDER_PRESETS } from './presets';
import { consumeOpenAiSseStream, parseOpenAiSseFrame } from './sseParser';
import {
  buildEndpointUrl,
  buildProviderAuthHeaders,
  detectCorsOrMixedContentDiagnostic,
  normalizeBaseUrl,
} from './urlUtils';

test('normalizeBaseUrl strips trailing slashes, duplicate /v1 segments, and endpoint suffixes', () => {
  assert.equal(normalizeBaseUrl('http://localhost:3001'), 'http://localhost:3001/v1');
  assert.equal(normalizeBaseUrl('http://localhost:3001/'), 'http://localhost:3001/v1');
  assert.equal(normalizeBaseUrl('http://localhost:3001/v1/'), 'http://localhost:3001/v1');
  assert.equal(normalizeBaseUrl('http://localhost:3001/v1/v1/'), 'http://localhost:3001/v1');
  assert.equal(
    normalizeBaseUrl('http://127.0.0.1:31415/v1/chat/completions'),
    'http://127.0.0.1:31415/v1'
  );
  assert.equal(
    normalizeBaseUrl('https://openrouter.ai/api/v1/'),
    'https://openrouter.ai/api/v1'
  );
  assert.equal(normalizeBaseUrl('/router-proxy/v1/v1/'), '/router-proxy/v1');
  assert.equal(
    buildEndpointUrl('http://localhost:3001/v1/', '/chat/completions', false),
    'http://localhost:3001/v1/chat/completions'
  );
  assert.equal(
    buildEndpointUrl('http://localhost:3001/v1/', '/models', true),
    '/router-proxy/v1/models'
  );
  assert.throws(() => normalizeBaseUrl('ftp://bad.host/v1'));
});

test('buildProviderAuthHeaders adds Bearer auth and sanitizes custom headers', () => {
  const profile = {
    ...BUILTIN_PROVIDER_PRESETS.custom_openai,
    customHeaders: [
      { key: 'HTTP-Referer', value: 'https://strata.local' },
      { key: 'X-Title', value: 'Strata RAG' },
      { key: 'Host', value: 'evil.example' }, // disallowed
      { key: 'Authorization', value: 'Bearer spoofed' }, // disallowed override
    ],
  };

  const headers = buildProviderAuthHeaders(profile, 'sk-test-token-1234', true);
  assert.equal(headers['Authorization'], 'Bearer sk-test-token-1234');
  assert.equal(headers['Content-Type'], 'application/json');
  assert.equal(headers['HTTP-Referer'], 'https://strata.local');
  assert.equal(headers['X-Title'], 'Strata RAG');
  assert.equal(headers['Host'], undefined);
});

test('normalizeModelCatalogResponse pins auto at top and preserves FreeLLMAPI execution_status badges', () => {
  const catalog = normalizeModelCatalogResponse({
    object: 'list',
    data: [
      { id: 'llama-3.3-70b-versatile', owned_by: 'groq', execution_status: 'ready' },
      { id: 'deepseek-r1', owned_by: 'openrouter', execution_status: 'exhausted' },
      { id: 'gpt-4o-mini', owned_by: 'openai', execution_status: 'needsKey' },
      { id: 'auto', owned_by: 'freellmapi', execution_status: 'ready' },
    ],
  });

  assert.equal(catalog[0].id, 'auto');
  assert.equal(catalog[0].isAuto, true);
  assert.equal(catalog[0].executionStatus, 'ready');
  assert.equal(catalog.length, 4);
  assert.equal(catalog[1].executionStatus, 'ready');
  assert.equal(catalog[2].executionStatus, 'exhausted');
  assert.equal(catalog[3].executionStatus, 'needsKey');
});

test('OpenAI SSE parser handles data: [DONE], fragmented chunks, usage, and upstream model switching', async () => {
  const doneFrame = parseOpenAiSseFrame('data: [DONE]');
  assert.equal(doneFrame.done, true);

  const chunks = [
    'data: {"model":"groq/llama-3.3-70b","choices":[{"delta":{"content":"Ring buffer "}}]}\n\n',
    'data: {"model":"cerebras/llama-3.3-70b","choices":[{"delta":{"content":"threshold is 78% [1]."}}]}\n',
    '\ndata: {"model":"cerebras/llama-3.3-70b","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":14}}\n\ndata: [DONE]\n\n',
  ];

  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const part of chunks) {
        controller.enqueue(encoder.encode(part));
      }
      controller.close();
    },
  });

  const deltas: string[] = [];
  const modelsSeen: string[] = [];
  const summary = await consumeOpenAiSseStream(
    stream,
    {
      onToken: (delta) => deltas.push(delta),
      onModelResolved: (m) => modelsSeen.push(m),
    },
    { startTimeMs: performance.now() }
  );

  assert.equal(summary.fullText, 'Ring buffer threshold is 78% [1].');
  assert.deepEqual(summary.switchedModels, ['groq/llama-3.3-70b', 'cerebras/llama-3.3-70b']);
  assert.equal(summary.resolvedModel, 'cerebras/llama-3.3-70b');
  assert.equal(summary.promptTokens, 120);
  assert.equal(summary.completionTokens, 14);
  assert.equal(deltas.length, 2);
  assert.equal(modelsSeen.length, 2);
});

test('detectCorsOrMixedContentDiagnostic surfaces actionable guidance for HTTPS -> http://localhost blocks', () => {
  const diag = detectCorsOrMixedContentDiagnostic(
    'http://localhost:3001/v1/models',
    new TypeError('Failed to fetch'),
    'https:'
  );
  assert.equal(diag.kind, 'cors_or_mixed_content');
  assert.ok(diag.message.includes('Mixed-content'));
  assert.ok(diag.action.includes('npm run dev'));
  assert.ok(diag.action.includes('/router-proxy'));
});

test('Vector Dimension Lock protects embedding space while allowing chat model switches freely', () => {
  const lock = createEmbeddingLock({
    providerId: 'gemini_native',
    providerName: 'Google Gemini Native',
    modelId: 'gemini-embedding-2',
    dimensions: 768,
  });

  // Same embedding model + dims -> compatible
  const ok = checkEmbeddingCompatibility(
    lock,
    { providerId: 'gemini_native', modelId: 'gemini-embedding-2' },
    768
  );
  assert.equal(ok.compatible, true);

  // Different embedding model -> blocked with actionable message
  const diffModel = checkEmbeddingCompatibility(lock, {
    providerId: 'freellmapi_local',
    modelId: 'text-embedding-3-small',
  });
  assert.equal(diffModel.compatible, false);
  assert.ok(diffModel.reason?.includes('Embedding space mismatch'));

  // Different observed vector dims -> blocked with dimension mismatch message
  const diffDims = checkEmbeddingCompatibility(
    lock,
    { providerId: 'gemini_native', modelId: 'gemini-embedding-2' },
    1536
  );
  assert.equal(diffDims.compatible, false);
  assert.ok(diffDims.reason?.includes('1536d'));
});

test('testRouterConnection captures HTTP statuses, latency, model count, and X-Routed-Via header', async () => {
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/models')) {
        return new Response(
          JSON.stringify({
            data: [{ id: 'llama-3.3-70b', execution_status: 'ready' }],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response(
        JSON.stringify({
          id: 'chatcmpl_1',
          model: 'groq/llama-3.3-70b-versatile',
          choices: [{ message: { role: 'assistant', content: 'ok' } }],
        }),
        {
          status: 200,
          headers: {
            'Content-Type': 'application/json',
            'X-Routed-Via': 'groq-free-tier',
          },
        }
      );
    }) as typeof fetch;

    const probe = await testRouterConnection(BUILTIN_PROVIDER_PRESETS.freellmapi_local, 'sk-demo');
    assert.equal(probe.ok, true);
    assert.equal(probe.modelsHttpStatus, 200);
    assert.equal(probe.chatHttpStatus, 200);
    assert.equal(probe.discoveredModelCount, 2); // auto + llama-3.3-70b
    assert.equal(probe.routedVia, 'groq-free-tier');
    assert.equal(probe.resolvedModel, 'groq/llama-3.3-70b-versatile');
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('embedOpenAiTexts surfaces actionable HTML diagnostic instead of Unexpected token <', async () => {
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = (async () =>
      new Response('<!doctype html><html><body>Router Dashboard</body></html>', {
        status: 200,
        headers: { 'Content-Type': 'text/html' },
      })) as typeof fetch;

    await assert.rejects(
      () =>
        embedOpenAiTexts(
          BUILTIN_PROVIDER_PRESETS.freellmapi_local,
          undefined,
          'text-embedding-3-small',
          ['hello world']
        ),
      /returned an HTML page.*Google Gemini Native/i
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

