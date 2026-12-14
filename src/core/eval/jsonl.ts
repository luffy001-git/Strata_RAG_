import { EvalCaseSchema, type Chunk, type Document, type EvalCase, type EvalRun } from '../../domain/schemas';

export interface JsonlParseResult {
  cases: EvalCase[];
  errors: Array<{ line: number; message: string }>;
}

export function parseEvalJsonl(rawText: string): JsonlParseResult {
  const lines = rawText.split(/\r?\n/);
  const cases: EvalCase[] = [];
  const errors: Array<{ line: number; message: string }> = [];

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;

    try {
      const parsed: unknown = JSON.parse(trimmed);
      const record =
        typeof parsed === 'object' && parsed !== null
          ? {
              id:
                'id' in parsed && typeof (parsed as { id: unknown }).id === 'string'
                  ? (parsed as { id: string }).id
                  : `case_${String(cases.length + 1).padStart(3, '0')}`,
              ...parsed,
            }
          : parsed;

      const validated = EvalCaseSchema.safeParse(record);
      if (!validated.success) {
        const issue = validated.error.issues[0];
        errors.push({
          line: i + 1,
          message: `${issue?.path.join('.') || 'schema'}: ${issue?.message ?? 'Invalid eval case'}`,
        });
      } else {
        cases.push(validated.data);
      }
    } catch (err) {
      errors.push({
        line: i + 1,
        message: err instanceof Error ? err.message : 'Malformed JSON line',
      });
    }
  }

  return { cases, errors };
}

export function serializeEvalJsonl(cases: EvalCase[]): string {
  return cases
    .map((c) =>
      JSON.stringify({
        id: c.id,
        question: c.question,
        expected_answer: c.expected_answer,
        ground_truth_snippet: c.ground_truth_snippet,
        expected_page: c.expected_page ?? null,
        is_unanswerable: c.is_unanswerable,
      })
    )
    .join('\n');
}

export function buildSampleTemplateCasesForDocument(
  document: Document | null,
  chunks: Chunk[]
): EvalCase[] {
  // If user loaded our sample Helios architecture spec, supply 5 exact high-signal starter cases
  if (document && document.fileName.includes('helios-distributed-kv')) {
    return [
      {
        id: 'tmpl_001',
        question: 'How long do Helios ReadIndex leases last by default, and what is the maximum staleness for bounded stale reads?',
        expected_answer: 'ReadIndex leases last 2,500 milliseconds by default. Bounded stale follower reads bound maximum staleness to 5,000 milliseconds.',
        ground_truth_snippet: 'linearizable reads via ReadIndex leases lasting 2,500 milliseconds',
        expected_page: 1,
        is_unanswerable: false,
      },
      {
        id: 'tmpl_002',
        question: 'At what L0 SSTable thresholds does Helios engage write throttling and stall foreground writes?',
        expected_answer: 'Write throttling engages at 40 MB/s when L0 exceeds 12 SSTables, and foreground writes stall at 20 L0 tables until compaction drains below 8 tables.',
        ground_truth_snippet: 'When L0 accumulates more than 12 SSTables, write throttling engages at 40 MB/s',
        expected_page: 2,
        is_unanswerable: false,
      },
      {
        id: 'tmpl_003',
        question: 'What range size triggers an atomic SplitTrigger command in Helios?',
        expected_answer: 'A range targets 512 MB nominally and triggers an atomic SplitTrigger command when it exceeds 640 MB.',
        ground_truth_snippet: 'When a range exceeds 640 MB, the leaseholder proposes an atomic SplitTrigger command',
        expected_page: 2,
        is_unanswerable: false,
      },
      {
        id: 'tmpl_004',
        question: 'How frequently are SPIFFE X.509 certificates rotated for mTLS inter-node traffic?',
        expected_answer: 'SPIFFE X.509 certificates for mTLS 1.3 inter-node traffic are rotated automatically every 12 hours.',
        ground_truth_snippet: 'short-lived SPIFFE X.509 certificates rotated automatically every 12 hours',
        expected_page: 3,
        is_unanswerable: false,
      },
      {
        id: 'tmpl_005',
        question: 'What is the annual enterprise licensing price per Helios storage node in USD?',
        expected_answer: 'Unanswerable — pricing and enterprise licensing terms are not mentioned in the architecture specification.',
        ground_truth_snippet: '',
        expected_page: null,
        is_unanswerable: true,
      },
    ];
  }

  // Generic starter template anchored directly to chunks of ANY user-uploaded PDF/MD/TXT document
  const selectedChunks = chunks.slice(0, 4);
  const generated: EvalCase[] = selectedChunks.map((chunk, idx) => {
    const cleanSentences = chunk.content
      .replace(/\s+/g, ' ')
      .split(/(?<=[.!?])\s+/)
      .filter((s) => s.length > 35);
    const snippet = (cleanSentences[0] ?? chunk.content.slice(0, 140)).slice(0, 160).trim();
    const header = chunk.sectionHeader || `Page ${chunk.pageNumber}`;

    return {
      id: `tmpl_${String(idx + 1).padStart(3, '0')}`,
      question: `According to "${header}" (page ${chunk.pageNumber}), what specific technical details or requirements are stated?`,
      expected_answer: snippet,
      ground_truth_snippet: snippet.slice(0, 110),
      expected_page: chunk.pageNumber,
      is_unanswerable: false,
    };
  });

  // Always include an unanswerable trap question to verify deterministic abstention
  generated.push({
    id: `tmpl_${String(generated.length + 1).padStart(3, '0')}`,
    question: `What confidential Q4 2029 boardroom acquisition budget in Swiss Francs is specified in "${document?.title ?? 'this document'}"?`,
    expected_answer: 'Unanswerable — this information is absent from the indexed document.',
    ground_truth_snippet: '',
    expected_page: null,
    is_unanswerable: true,
  });

  return generated;
}

export function generateReadmeBenchmarkMarkdown(
  runs: EvalRun[],
  adapterLabel: string
): string {
  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

  const rows = runs.map((run) => {
    const cfg = `${run.strategy.chunkingStrategy} (${run.strategy.chunkSize}/${run.strategy.chunkOverlap}) · ${run.strategy.retrievalMode.toUpperCase()}${run.strategy.useReranker ? ' + Rerank' : ''}`;
    return `| ${run.name} | ${cfg} | ${pct(run.summary.hitRateAtK)} | ${run.summary.mrr.toFixed(3)} | ${pct(run.summary.avgGroundedness)} | ${pct(run.summary.abstentionAccuracy)} | ${run.summary.latencyP50Ms}ms / ${run.summary.latencyP95Ms}ms | $${run.summary.totalCostUsd.toFixed(5)} |`;
  });

  return [
    '## RAG Evaluation Benchmark Report',
    '',
    `Generated by **Strata RAG Workbench** · Storage Backend: \`${adapterLabel}\` · Generated: ${new Date().toISOString()}`,
    '',
    '### Strategy Comparison Matrix',
    '',
    '| Run | Pipeline Strategy | Hit Rate@K | MRR | Groundedness | Abstention Acc. | Latency (P50 / P95) | Est. Cost |',
    '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ...(rows.length > 0
      ? rows
      : ['| _No completed runs yet_ | — | — | — | — | — | — | — |']),
    '',
    '### Architecture Summary',
    '',
    '- **Ingestion:** Client-side PDF (`pdfjs-dist`), Markdown, and Text parsing with SHA-256 content hashing for idempotent deduplication.',
    '- **Chunking:** Pluggable Fixed-Size sliding window and Recursive Structure-Aware Semantic chunker with overlap boundary preservation.',
    '- **Hybrid Retrieval:** Dense cosine similarity (`gemini-embedding-2`) fused with Sparse Okapi BM25 via Reciprocal Rank Fusion (`k = 60`), plus optional zero-token cross-encoder reranking (`gemini-decision-1`).',
    '- **Grounding & Abstention:** Deterministic confidence threshold gating paired with inline `[N]` citation linking (`gemini-3.5-flash-lite`) and LLM-as-a-judge rubric verification.',
    '- **Persistence:** Hexagonal `IRagRepository` supporting PostgreSQL + `pgvector` (HNSW + GIN FTS + SQL RRF RPC) and local browser IndexedDB.',
  ].join('\n');
}
