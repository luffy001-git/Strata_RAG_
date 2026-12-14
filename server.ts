import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { z } from 'zod';
import {
  embedTextsServer,
  formatGeminiError,
  generateDraftEvalCasesServer,
  judgeGroundedAnswerServer,
  rerankCandidatesServer,
  streamGenerateGroundedServer,
  streamRerankAndGenerateServer,
  verifyApiKeyServer,
} from './server/gemini.ts';
import {
  extractBearerToken,
  maskApiKey,
  parseSessionCookie,
  SESSION_COOKIE_NAME,
  UserKeyVault,
  validateApiKeyFormat,
} from './server/keyStore.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

const userKeyVault = new UserKeyVault(256, 24 * 60 * 60 * 1000);

const SaveApiKeyRequestSchema = z.object({
  apiKey: z.string().min(16, 'API key looks too short (minimum 16 characters).').max(256),
});

const EmbedRequestSchema = z.object({
  texts: z.array(z.string().min(1).max(16000)).min(1).max(32),
});

const RerankRequestSchema = z.object({
  query: z.string().min(1).max(2000),
  candidates: z
    .array(
      z.object({
        chunkId: z.string().min(1),
        sectionHeader: z.string().max(400),
        pageNumber: z.number().int().min(1),
        content: z.string().min(1).max(12000),
      })
    )
    .min(1)
    .max(25),
});

const GenerateRequestSchema = z.object({
  systemInstruction: z.string().min(1).max(16000),
  userPrompt: z.string().min(1).max(60000),
});

const RerankAndStreamRequestSchema = z.object({
  query: z.string().min(1).max(2000),
  topK: z.number().int().min(1).max(20),
  abstentionThreshold: z.number().min(0).max(1),
  useReranker: z.boolean(),
  candidates: z
    .array(
      z.object({
        chunkId: z.string().min(1),
        sectionHeader: z.string().max(400),
        pageNumber: z.number().int().min(1),
        content: z.string().min(1).max(12000),
        effectiveScore: z.number(),
      })
    )
    .max(25),
});

const JudgeRequestSchema = z.object({
  question: z.string().min(1).max(2000),
  expectedAnswer: z.string().max(4000),
  actualAnswer: z.string().max(8000),
  isUnanswerable: z.boolean(),
  abstained: z.boolean(),
  chunks: z
    .array(
      z.object({
        citationIndex: z.number().int().min(1),
        pageNumber: z.number().int().min(1),
        content: z.string().max(6000),
      })
    )
    .max(20),
});

const GenerateEvalCasesRequestSchema = z.object({
  documentTitle: z.string().min(1).max(300),
  targetCount: z.number().int().min(5).max(25).default(20),
  chunks: z
    .array(
      z.object({
        pageNumber: z.number().int().min(1),
        sectionHeader: z.string().max(400),
        content: z.string().min(1).max(6000),
      })
    )
    .min(1)
    .max(40),
});

interface ResolvedKeyContext {
  apiKeyOverride?: string;
  isCustomKey: boolean;
  customKeyHint: string | null;
  sessionToken: string | null;
  updatedAt: string | null;
}

function getRequestSessionToken(req: Request): string | null {
  return (
    extractBearerToken(req.header('authorization')) ??
    parseSessionCookie(req.header('cookie'))
  );
}

function resolveRequestKeyContext(req: Request): ResolvedKeyContext {
  const directHeaderKey = req.header('x-gemini-api-key')?.trim();
  if (directHeaderKey) {
    return {
      apiKeyOverride: directHeaderKey,
      isCustomKey: true,
      customKeyHint: maskApiKey(directHeaderKey),
      sessionToken: null,
      updatedAt: null,
    };
  }

  const sessionToken = getRequestSessionToken(req);
  const entry = userKeyVault.getEntry(sessionToken);
  if (entry) {
    return {
      apiKeyOverride: entry.apiKey,
      isCustomKey: true,
      customKeyHint: entry.hint,
      sessionToken,
      updatedAt: entry.updatedAt,
    };
  }

  return {
    apiKeyOverride: undefined,
    isCustomKey: false,
    customKeyHint: null,
    sessionToken: null,
    updatedAt: null,
  };
}

function isSecureRequest(req: Request): boolean {
  return req.secure || req.header('x-forwarded-proto')?.split(',')[0]?.trim() === 'https';
}

function setSessionCookie(req: Request, res: Response, token: string): void {
  const maxAgeSec = 24 * 60 * 60;
  if (isSecureRequest(req)) {
    res.setHeader(
      'Set-Cookie',
      `${SESSION_COOKIE_NAME}=${token}; Path=/; HttpOnly; Secure; SameSite=None; Partitioned; Max-Age=${maxAgeSec}`
    );
  } else {
    res.setHeader(
      'Set-Cookie',
      `${SESSION_COOKIE_NAME}=${token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAgeSec}`
    );
  }
}

function clearSessionCookie(req: Request, res: Response): void {
  if (isSecureRequest(req)) {
    res.setHeader(
      'Set-Cookie',
      `${SESSION_COOKIE_NAME}=; Path=/; HttpOnly; Secure; SameSite=None; Partitioned; Max-Age=0`
    );
  } else {
    res.setHeader(
      'Set-Cookie',
      `${SESSION_COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0`
    );
  }
}

function verifyMutationOrigin(req: Request): boolean {
  if (req.header('x-requested-with') === 'StrataRAG') return true;
  if (extractBearerToken(req.header('authorization'))) return true;
  const origin = req.header('origin');
  if (!origin) return true; // Non-browser CLI / curl requests
  const expectedHost = req.header('x-forwarded-host') || req.header('host');
  if (!expectedHost) return false;
  try {
    return new URL(origin).host === expectedHost;
  } catch {
    return false;
  }
}

async function bootstrap() {
  const app = express();
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '16mb' }));

  app.get('/api/health', (req: Request, res: Response) => {
    const hasServerDefault = Boolean(process.env.GEMINI_API_KEY?.trim());
    const keyCtx = resolveRequestKeyContext(req);
    res.json({
      status: 'ok',
      geminiConfigured: keyCtx.isCustomKey || hasServerDefault,
      keyMode: keyCtx.isCustomKey ? 'custom' : hasServerDefault ? 'server_default' : 'unconfigured',
      timestamp: new Date().toISOString(),
    });
  });

  app.get('/api/gemini/key-status', (req: Request, res: Response) => {
    const hasServerDefault = Boolean(process.env.GEMINI_API_KEY?.trim());
    const keyCtx = resolveRequestKeyContext(req);
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      mode: keyCtx.isCustomKey ? 'custom' : hasServerDefault ? 'server_default' : 'unconfigured',
      hasServerDefault,
      customKeyHint: keyCtx.customKeyHint,
      updatedAt: keyCtx.updatedAt,
    });
  });

  app.post('/api/gemini/key', async (req: Request, res: Response) => {
    if (!verifyMutationOrigin(req)) {
      res.status(403).json({ error: 'Cross-origin key mutation blocked.' });
      return;
    }

    const parsed = SaveApiKeyRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid API key payload' });
      return;
    }

    const formatCheck = validateApiKeyFormat(parsed.data.apiKey);
    if (!formatCheck.valid) {
      res.status(400).json({ error: formatCheck.reason ?? 'Invalid API key format.' });
      return;
    }

    try {
      const { latencyMs } = await verifyApiKeyServer(parsed.data.apiKey);
      const existingToken = getRequestSessionToken(req);
      const saved = userKeyVault.saveKey(existingToken, parsed.data.apiKey);
      const hasServerDefault = Boolean(process.env.GEMINI_API_KEY?.trim());

      setSessionCookie(req, res, saved.token);
      res.setHeader('Cache-Control', 'no-store');
      res.json({
        ok: true,
        sessionToken: saved.token,
        mode: 'custom',
        hasServerDefault,
        customKeyHint: saved.hint,
        updatedAt: saved.updatedAt,
        latencyMs,
      });
    } catch (err) {
      const formatted = formatGeminiError(err, true);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.delete('/api/gemini/key', (req: Request, res: Response) => {
    if (!verifyMutationOrigin(req)) {
      res.status(403).json({ error: 'Cross-origin key mutation blocked.' });
      return;
    }

    const existingToken = getRequestSessionToken(req);
    userKeyVault.removeKey(existingToken);
    clearSessionCookie(req, res);

    const hasServerDefault = Boolean(process.env.GEMINI_API_KEY?.trim());
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      ok: true,
      mode: hasServerDefault ? 'server_default' : 'unconfigured',
      hasServerDefault,
      customKeyHint: null,
      updatedAt: null,
    });
  });

  app.post('/api/gemini/embed', async (req: Request, res: Response) => {
    const parsed = EmbedRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid embed payload' });
      return;
    }

    const keyCtx = resolveRequestKeyContext(req);
    try {
      const result = await embedTextsServer(parsed.data.texts, keyCtx.apiKeyOverride);
      res.json(result);
    } catch (err) {
      const formatted = formatGeminiError(err, keyCtx.isCustomKey);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/gemini/rerank', async (req: Request, res: Response) => {
    const parsed = RerankRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid rerank payload' });
      return;
    }

    const keyCtx = resolveRequestKeyContext(req);
    try {
      const result = await rerankCandidatesServer(
        parsed.data.query,
        parsed.data.candidates,
        keyCtx.apiKeyOverride
      );
      res.json(result);
    } catch (err) {
      const formatted = formatGeminiError(err, keyCtx.isCustomKey);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/gemini/generate', async (req: Request, res: Response) => {
    const parsed = GenerateRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid generate payload' });
      return;
    }

    const keyCtx = resolveRequestKeyContext(req);

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    let clientDisconnected = false;
    res.on('close', () => {
      if (!res.writableEnded) {
        clientDisconnected = true;
      }
    });

    const writeEvent = (event: string, data: Record<string, unknown>) => {
      if (clientDisconnected || res.writableEnded) return;
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    try {
      await streamGenerateGroundedServer(
        parsed.data.systemInstruction,
        parsed.data.userPrompt,
        {
          onToken: (text) => writeEvent('token', { text }),
          onUsage: (promptTokens, completionTokens) =>
            writeEvent('usage', { promptTokens, completionTokens }),
        },
        () => clientDisconnected,
        keyCtx.apiKeyOverride
      );
      writeEvent('done', { ok: true });
    } catch (err) {
      const formatted = formatGeminiError(err, keyCtx.isCustomKey);
      writeEvent('error', { error: formatted.message, status: formatted.status });
    } finally {
      if (!res.writableEnded) {
        res.end();
      }
    }
  });

  app.post('/api/gemini/rerank-and-stream', async (req: Request, res: Response) => {
    const parsed = RerankAndStreamRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      res
        .status(400)
        .json({ error: parsed.error.issues[0]?.message ?? 'Invalid rerank-and-stream payload' });
      return;
    }

    const keyCtx = resolveRequestKeyContext(req);

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    let clientDisconnected = false;
    res.on('close', () => {
      if (!res.writableEnded) {
        clientDisconnected = true;
      }
    });

    const writeEvent = (event: string, data: Record<string, unknown>) => {
      if (clientDisconnected || res.writableEnded) return;
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    try {
      await streamRerankAndGenerateServer(
        parsed.data,
        {
          onReranked: (data) => writeEvent('reranked', data),
          onAbstained: (data) => writeEvent('abstained', data),
          onToken: (text) => writeEvent('token', { text }),
          onUsage: (promptTokens, completionTokens) =>
            writeEvent('usage', { promptTokens, completionTokens }),
        },
        () => clientDisconnected,
        keyCtx.apiKeyOverride
      );
      writeEvent('done', { ok: true });
    } catch (err) {
      const formatted = formatGeminiError(err, keyCtx.isCustomKey);
      writeEvent('error', { error: formatted.message, status: formatted.status });
    } finally {
      if (!res.writableEnded) {
        res.end();
      }
    }
  });

  app.post('/api/gemini/judge', async (req: Request, res: Response) => {
    const parsed = JudgeRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid judge payload' });
      return;
    }

    const keyCtx = resolveRequestKeyContext(req);
    try {
      const result = await judgeGroundedAnswerServer(parsed.data, keyCtx.apiKeyOverride);
      res.json(result);
    } catch (err) {
      const formatted = formatGeminiError(err, keyCtx.isCustomKey);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/gemini/generate-eval-cases', async (req: Request, res: Response) => {
    const parsed = GenerateEvalCasesRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      res
        .status(400)
        .json({ error: parsed.error.issues[0]?.message ?? 'Invalid eval generation payload' });
      return;
    }

    const keyCtx = resolveRequestKeyContext(req);
    try {
      const cases = await generateDraftEvalCasesServer(parsed.data, keyCtx.apiKeyOverride);
      res.json({ cases });
    } catch (err) {
      const formatted = formatGeminiError(err, keyCtx.isCustomKey);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  if (!IS_PROD) {
    const ALLOWED_ROUTER_PROXY_PATHS = new Set([
      '/v1/models',
      '/v1/chat/completions',
      '/v1/embeddings',
    ]);
    const rawTarget = (process.env.VITE_LOCAL_ROUTER_TARGET || 'http://127.0.0.1:3001').replace(/\/+$/, '');
    let safeLocalTarget: string | null = null;
    try {
      const parsedTarget = new URL(rawTarget);
      if (
        (parsedTarget.protocol === 'http:' || parsedTarget.protocol === 'https:') &&
        (parsedTarget.hostname === '127.0.0.1' ||
          parsedTarget.hostname === 'localhost' ||
          parsedTarget.hostname === '[::1]')
      ) {
        safeLocalTarget = parsedTarget.origin;
      }
    } catch {
      safeLocalTarget = null;
    }

    app.use('/router-proxy', async (req: Request, res: Response) => {
      if (!safeLocalTarget) {
        res.status(400).json({
          error: 'VITE_LOCAL_ROUTER_TARGET must be a localhost/127.0.0.1 URL.',
        });
        return;
      }

      const subPath = req.path;
      if (!ALLOWED_ROUTER_PROXY_PATHS.has(subPath)) {
        res.status(403).json({
          error: `Path "${subPath}" is not an allowed OpenAI-compatible router endpoint.`,
        });
        return;
      }

      if (req.method !== 'GET' && req.method !== 'POST') {
        res.status(405).json({ error: 'Only GET and POST are supported on /router-proxy.' });
        return;
      }

      const controller = new AbortController();
      res.on('close', () => {
        if (!res.writableEnded) controller.abort();
      });

      const upstreamHeaders: Record<string, string> = {};
      const authHeader = req.header('authorization');
      if (authHeader) upstreamHeaders['Authorization'] = authHeader;
      const contentType = req.header('content-type');
      if (contentType) upstreamHeaders['Content-Type'] = contentType;
      const acceptHeader = req.header('accept');
      if (acceptHeader) upstreamHeaders['Accept'] = acceptHeader;

      // Forward safe custom x-* headers (excluding internal host/proxy headers)
      for (const [k, v] of Object.entries(req.headers)) {
        if (
          k.startsWith('x-') &&
          !k.startsWith('x-forwarded-') &&
          k !== 'x-real-ip' &&
          k !== 'x-requested-with' &&
          typeof v === 'string'
        ) {
          upstreamHeaders[k] = v;
        }
      }

      try {
        const upstreamRes = await fetch(`${safeLocalTarget}${subPath}`, {
          method: req.method,
          headers: upstreamHeaders,
          body: req.method === 'POST' ? JSON.stringify(req.body ?? {}) : undefined,
          signal: controller.signal,
        });

        res.status(upstreamRes.status);
        const upstreamContentType = upstreamRes.headers.get('content-type');
        if (upstreamContentType) res.setHeader('Content-Type', upstreamContentType);
        const routedVia =
          upstreamRes.headers.get('x-routed-via') ||
          upstreamRes.headers.get('x-provider') ||
          upstreamRes.headers.get('x-upstream-provider');
        if (routedVia) {
          res.setHeader('X-Routed-Via', routedVia);
          res.setHeader('Access-Control-Expose-Headers', 'X-Routed-Via');
        }
        res.setHeader('Cache-Control', 'no-cache, no-transform');

        if (!upstreamRes.body) {
          res.end();
          return;
        }

        const reader = upstreamRes.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!res.writableEnded) {
            res.write(Buffer.from(value));
          }
        }
        if (!res.writableEnded) res.end();
      } catch (err) {
        if (controller.signal.aborted) return;
        const msg = err instanceof Error ? err.message : 'Upstream local router unreachable.';
        if (!res.headersSent) {
          res.status(502).json({
            error: `Local router proxy (${safeLocalTarget}${subPath}) failed: ${msg}`,
          });
        } else if (!res.writableEnded) {
          res.end();
        }
      }
    });

    app.use('/api', (_req: Request, res: Response) => {
      res.status(404).json({ error: 'API endpoint not found.' });
    });

    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use('/router-proxy', (_req: Request, res: Response) => {
      res.status(502).json({
        error:
          'Local /router-proxy is only available when running locally via `npm run dev`. Use an HTTPS gateway URL or keep Embedding Model on Google Gemini Native.',
      });
    });
    app.use('/api', (_req: Request, res: Response) => {
      res.status(404).json({ error: 'API endpoint not found.' });
    });

    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build artifacts not found. Run npm run build first.');
      }
    });
  }

  // Ensure JSON/Express middleware errors (e.g. body size or malformed JSON) never return HTML <!DOCTYPE html>
  app.use((err: unknown, req: Request, res: Response, next: express.NextFunction) => {
    if (res.headersSent) {
      next(err);
      return;
    }
    const status =
      typeof err === 'object' &&
      err !== null &&
      'status' in err &&
      typeof (err as { status: unknown }).status === 'number'
        ? (err as { status: number }).status
        : 500;
    const message = err instanceof Error ? err.message : 'Internal server error.';
    if (req.path.startsWith('/api/') || req.path.startsWith('/router-proxy/')) {
      res.status(status).json({ error: message });
      return;
    }
    res.status(status).json({ error: message });
  });

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Strata RAG Workbench listening on http://0.0.0.0:${PORT}`);
  });
}

bootstrap().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
