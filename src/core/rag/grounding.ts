import type { RetrievedChunk } from '../../domain/schemas';

export const ABSTENTION_MESSAGE =
  'Insufficient evidence in indexed documents to answer this reliably.';

export interface AbstentionCheckResult {
  shouldAbstain: boolean;
  topScore: number;
  reason: string | null;
}

export function evaluateAbstention(
  retrievedChunks: RetrievedChunk[],
  threshold: number
): AbstentionCheckResult {
  if (retrievedChunks.length === 0) {
    return {
      shouldAbstain: true,
      topScore: 0,
      reason: 'Zero candidate chunks matched the query across the selected corpus.',
    };
  }

  const topScore = Math.max(...retrievedChunks.map((c) => c.effectiveScore));

  if (topScore < threshold) {
    const scoreKind = retrievedChunks[0]?.rerankScore !== null ? 'rerank' : 'retrieval';
    return {
      shouldAbstain: true,
      topScore,
      reason: `Top ${scoreKind} confidence (${topScore.toFixed(3)}) fell below configured abstention threshold (${threshold.toFixed(2)}).`,
    };
  }

  return {
    shouldAbstain: false,
    topScore,
    reason: null,
  };
}

export function buildStrictGroundedPrompts(
  query: string,
  retrievedChunks: RetrievedChunk[]
): { systemInstruction: string; userPrompt: string } {
  const systemInstruction = [
    'Strict evidence-grounded technical QA engine.',
    '1. Answer ONLY from CONTEXT CHUNKS. Never invent facts or defaults.',
    '2. Cite every factual claim inline with [N] (e.g. [1], [1][2]).',
    `3. If chunks lack sufficient evidence, reply ONLY with: "${ABSTENTION_MESSAGE}"`,
    '4. Be concise, direct, and technical (short bullets or 2-4 crisp sentences).',
  ].join('\n');

  const contextBlock = retrievedChunks
    .map(
      (chunk) =>
        `[${chunk.citationIndex}] (p.${chunk.pageNumber}${chunk.sectionHeader ? ` | ${chunk.sectionHeader}` : ''})\n${chunk.content}`
    )
    .join('\n---\n');

  const userPrompt = `CONTEXT:\n${contextBlock}\n\nQUESTION: ${query}\nANSWER:`;

  return { systemInstruction, userPrompt };
}

export function extractCitedIndices(answer: string, maxCitationIndex: number): number[] {
  const found = new Set<number>();
  const regex = /\[(\d+)\]/g;
  let match: RegExpExecArray | null = regex.exec(answer);
  while (match !== null) {
    const idx = Number.parseInt(match[1], 10);
    if (Number.isFinite(idx) && idx >= 1 && idx <= maxCitationIndex) {
      found.add(idx);
    }
    match = regex.exec(answer);
  }
  return Array.from(found).sort((a, b) => a - b);
}

export function isAbstentionAnswer(answer: string): boolean {
  const normalized = answer.trim().toLowerCase();
  return (
    normalized.includes('insufficient evidence in indexed documents') ||
    normalized.includes('cannot answer this reliably based on the indexed documents')
  );
}

// Conservative reference pricing ($/1M tokens) for Gemini Flash + Embedding telemetry estimation
const EMBED_COST_PER_M = 0.02;
const INPUT_COST_PER_M = 0.15;
const OUTPUT_COST_PER_M = 0.6;

export function estimateCostUsd(
  embeddingTokens: number,
  promptTokens: number,
  completionTokens: number
): number {
  const cost =
    (embeddingTokens / 1_000_000) * EMBED_COST_PER_M +
    (promptTokens / 1_000_000) * INPUT_COST_PER_M +
    (completionTokens / 1_000_000) * OUTPUT_COST_PER_M;
  return Number(cost.toFixed(6));
}
