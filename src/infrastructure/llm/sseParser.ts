export interface OpenAiSseDeltaResult {
  done: boolean;
  textDelta: string;
  model: string | null;
  finishReason: string | null;
  usage: { promptTokens: number; completionTokens: number } | null;
  errorMessage: string | null;
}

/**
 * Parses a single OpenAI-compatible SSE `data: ...` payload frame.
 * Handles `data: [DONE]`, multi-line data blocks, upstream router model switching
 * (when a router swaps `model` dynamically mid-stream or resolves `auto` -> actual ID),
 * and streaming usage summaries.
 */
export function parseOpenAiSseFrame(rawFrame: string): OpenAiSseDeltaResult {
  const lines = rawFrame.split(/\r?\n/);
  const dataParts: string[] = [];

  for (const line of lines) {
    if (line.startsWith('data:')) {
      dataParts.push(line.slice(5).trim());
    }
  }

  if (dataParts.length === 0) {
    return {
      done: false,
      textDelta: '',
      model: null,
      finishReason: null,
      usage: null,
      errorMessage: null,
    };
  }

  const payloadText = dataParts.join('\n').trim();
  if (payloadText === '[DONE]') {
    return {
      done: true,
      textDelta: '',
      model: null,
      finishReason: 'stop',
      usage: null,
      errorMessage: null,
    };
  }

  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(payloadText) as Record<string, unknown>;
  } catch {
    return {
      done: false,
      textDelta: '',
      model: null,
      finishReason: null,
      usage: null,
      errorMessage: null,
    };
  }

  if (parsed.error && typeof parsed.error === 'object') {
    const errObj = parsed.error as { message?: unknown };
    return {
      done: true,
      textDelta: '',
      model: null,
      finishReason: 'error',
      usage: null,
      errorMessage:
        typeof errObj.message === 'string' ? errObj.message : 'Upstream router stream error.',
    };
  }

  const model = typeof parsed.model === 'string' && parsed.model.trim() ? parsed.model.trim() : null;
  let textDelta = '';
  let finishReason: string | null = null;

  if (Array.isArray(parsed.choices) && parsed.choices.length > 0) {
    const choice = parsed.choices[0] as Record<string, unknown>;
    if (typeof choice.finish_reason === 'string') {
      finishReason = choice.finish_reason;
    }
    const delta = choice.delta as Record<string, unknown> | undefined;
    if (delta && typeof delta.content === 'string') {
      textDelta = delta.content;
    } else if (
      choice.message &&
      typeof choice.message === 'object' &&
      typeof (choice.message as Record<string, unknown>).content === 'string'
    ) {
      // Fallback for non-streaming single-chunk fallback frames emitted by some routers
      textDelta = (choice.message as Record<string, unknown>).content as string;
    }
  }

  let usage: { promptTokens: number; completionTokens: number } | null = null;
  if (parsed.usage && typeof parsed.usage === 'object') {
    const u = parsed.usage as Record<string, unknown>;
    const promptTokens = typeof u.prompt_tokens === 'number' ? u.prompt_tokens : 0;
    const completionTokens = typeof u.completion_tokens === 'number' ? u.completion_tokens : 0;
    if (promptTokens > 0 || completionTokens > 0) {
      usage = { promptTokens, completionTokens };
    }
  }

  return {
    done: false,
    textDelta,
    model,
    finishReason,
    usage,
    errorMessage: null,
  };
}

export interface StreamParseSummary {
  fullText: string;
  resolvedModel: string | null;
  switchedModels: string[];
  promptTokens: number;
  completionTokens: number;
  ttftMs: number;
  generateMs: number;
}

export async function consumeOpenAiSseStream(
  body: ReadableStream<Uint8Array>,
  callbacks: {
    onToken: (delta: string, accumulated: string) => void;
    onModelResolved?: (modelId: string) => void;
  },
  options: { startTimeMs: number; signal?: AbortSignal }
): Promise<StreamParseSummary> {
  const reader = body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let fullText = '';
  let resolvedModel: string | null = null;
  const switchedModels: string[] = [];
  let promptTokens = 0;
  let completionTokens = 0;
  let ttftMs = 0;
  let receivedToken = false;

  const handleFrame = (frame: string): boolean => {
    const result = parseOpenAiSseFrame(frame);
    if (result.errorMessage) {
      throw new Error(result.errorMessage);
    }
    if (result.model) {
      if (resolvedModel !== result.model) {
        resolvedModel = result.model;
        if (!switchedModels.includes(result.model)) {
          switchedModels.push(result.model);
        }
        callbacks.onModelResolved?.(result.model);
      }
    }
    if (result.usage) {
      promptTokens = result.usage.promptTokens;
      completionTokens = result.usage.completionTokens;
    }
    if (result.textDelta) {
      if (!receivedToken) {
        receivedToken = true;
        const deltaMs = Math.max(0, performance.now() - options.startTimeMs);
        ttftMs = deltaMs < 10 ? Number(deltaMs.toFixed(1)) : Math.round(deltaMs);
      }
      fullText += result.textDelta;
      callbacks.onToken(result.textDelta, fullText);
    }
    return result.done;
  };

  try {
    while (true) {
      if (options.signal?.aborted) {
        await reader.cancel();
        throw new DOMException('Generation aborted', 'AbortError');
      }
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIdx = buffer.search(/\r?\n\r?\n/);
      while (sepIdx !== -1) {
        const frame = buffer.slice(0, sepIdx).trim();
        const matchLen = buffer.slice(sepIdx).startsWith('\r\n\r\n') ? 4 : 2;
        buffer = buffer.slice(sepIdx + matchLen);
        if (frame) {
          const isDone = handleFrame(frame);
          if (isDone) {
            await reader.cancel();
            break;
          }
        }
        sepIdx = buffer.search(/\r?\n\r?\n/);
      }
    }

    if (buffer.trim()) {
      handleFrame(buffer.trim());
    }
  } finally {
    reader.releaseLock();
  }

  const generateMs = Math.max(0, Math.round(performance.now() - options.startTimeMs));
  if (!receivedToken) {
    ttftMs = generateMs;
  }

  return {
    fullText,
    resolvedModel,
    switchedModels,
    promptTokens,
    completionTokens,
    ttftMs,
    generateMs,
  };
}
