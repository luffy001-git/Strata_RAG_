import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Check,
  Copy,
  FileText,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Square,
  Trash2,
} from 'lucide-react';
import { findDocumentsNeedingReindex } from '../../core/eval/metrics';
import { reindexDocumentPipeline } from '../../core/ingestion/pipeline';
import { executeRagQuery } from '../../core/rag/engine';
import type {
  Document,
  RetrievalMode,
  RetrievalTrace,
  RetrievedChunk,
  StrategyConfig,
} from '../../domain/schemas';
import type { IRagRepository } from '../../infrastructure/db/repository';
import { CitationMarkdown } from '../CitationMarkdown';

interface QueryWorkbenchProps {
  repository: IRagRepository;
  documents: Document[];
  traces: RetrievalTrace[];
  strategy: StrategyConfig;
  onStrategyChange: (next: StrategyConfig) => void;
  onTraceRecorded: (trace: RetrievalTrace) => void;
  onTraceDeleted: (traceId: string) => void;
  onCorpusChanged: () => Promise<void>;
  onNavigateToCorpus: () => void;
}

const RETRIEVAL_MODES: Array<{ value: RetrievalMode; label: string }> = [
  { value: 'dense', label: 'Dense' },
  { value: 'bm25', label: 'BM25' },
  { value: 'hybrid', label: 'Hybrid RRF' },
];

function formatLatencyMs(ms: number): string {
  if (ms > 0 && ms < 10) {
    return `${ms.toFixed(1)}ms`;
  }
  return `${Math.round(ms)}ms`;
}

export function QueryWorkbench({
  repository,
  documents,
  traces,
  strategy,
  onStrategyChange,
  onTraceRecorded,
  onTraceDeleted,
  onCorpusChanged,
  onNavigateToCorpus,
}: QueryWorkbenchProps) {
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [queryInput, setQueryInput] = useState('');
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);

  // Live streaming query state
  const [isRunning, setIsRunning] = useState(false);
  const [liveStage, setLiveStage] = useState<'embedding' | 'retrieving' | 'reranking' | 'generating' | null>(null);
  const [liveQuery, setLiveQuery] = useState('');
  const [liveAnswer, setLiveAnswer] = useState('');
  const [liveChunks, setLiveChunks] = useState<RetrievedChunk[]>([]);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isReindexing, setIsReindexing] = useState(false);
  const [reindexStatus, setReindexStatus] = useState<string | null>(null);

  // Interactive citation inspection state
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [pinnedCitation, setPinnedCitation] = useState<number | null>(null);
  const [expandedChunkIds, setExpandedChunkIds] = useState<Set<string>>(() => new Set());
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const chunkRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const pendingAnswerRef = useRef<string | null>(null);
  const rafIdRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
      }
    };
  }, []);

  // Automatically select all documents when corpus loads if user hasn't narrowed selection
  useEffect(() => {
    const validDocSet = new Set(documents.map((d) => d.id));
    setSelectedDocIds((prev) => {
      const validPrev = prev.filter((id) => validDocSet.has(id));
      if (validPrev.length > 0) return validPrev;
      return documents.map((d) => d.id);
    });
  }, [documents]);

  // Default to the latest trace when available
  useEffect(() => {
    if (!selectedTraceId && traces.length > 0) {
      setSelectedTraceId(traces[0].id);
    } else if (selectedTraceId && !traces.some((t) => t.id === selectedTraceId)) {
      setSelectedTraceId(traces[0]?.id ?? null);
    }
  }, [traces, selectedTraceId]);

  const selectedDocSet = useMemo(() => new Set(selectedDocIds), [selectedDocIds]);

  const mismatchedChunkingDocs = useMemo(() => {
    const activeDocs = documents.filter((d) => selectedDocSet.has(d.id));
    return findDocumentsNeedingReindex(activeDocs, strategy, {
      matchSizeAndOverlap: false,
    }) as Document[];
  }, [documents, selectedDocSet, strategy]);

  const activeTrace = useMemo(
    () => traces.find((t) => t.id === selectedTraceId) ?? null,
    [traces, selectedTraceId]
  );

  const activeTraceChunkMap = useMemo(() => {
    const map = new Map<number, RetrievedChunk>();
    if (activeTrace) {
      for (let i = 0; i < activeTrace.retrievedChunks.length; i++) {
        const c = activeTrace.retrievedChunks[i];
        map.set(c.citationIndex, c);
      }
    }
    return map;
  }, [activeTrace]);

  const displayedChunks = isRunning ? liveChunks : activeTrace?.retrievedChunks ?? [];
  const activeCitation = highlightedCitation ?? pinnedCitation;

  const scrollToCitationChunk = (citationIndex: number) => {
    setPinnedCitation(citationIndex);
    const el = chunkRefs.current.get(citationIndex);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  };

  const toggleChunkExpand = (chunkId: string) => {
    setExpandedChunkIds((prev) => {
      const next = new Set(prev);
      if (next.has(chunkId)) next.delete(chunkId);
      else next.add(chunkId);
      return next;
    });
  };

  const handleSyncChunkingStrategy = async () => {
    if (mismatchedChunkingDocs.length === 0 || isReindexing) return;
    setErrorMessage(null);
    setIsReindexing(true);
    try {
      const targetSize = strategy.chunkingStrategy === 'fixed' ? 512 : 600;
      const targetOverlap = strategy.chunkingStrategy === 'fixed' ? 64 : 100;
      for (let i = 0; i < mismatchedChunkingDocs.length; i++) {
        const doc = mismatchedChunkingDocs[i];
        setReindexStatus(
          `Re-indexing ${i + 1}/${mismatchedChunkingDocs.length}: ${doc.title.slice(0, 28)}…`
        );
        await reindexDocumentPipeline({
          document: doc,
          repository,
          chunkingStrategy: strategy.chunkingStrategy,
          chunkSize: targetSize,
          chunkOverlap: targetOverlap,
          onProgress: (ev) => {
            setReindexStatus(ev.message);
          },
        });
      }
      await onCorpusChanged();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Re-indexing failed.');
    } finally {
      setIsReindexing(false);
      setReindexStatus(null);
    }
  };

  const toggleDocSelection = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleRunQuery = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = queryInput.trim();
    if (!trimmed) {
      setErrorMessage('Enter a question to execute retrieval and grounded generation.');
      return;
    }
    if (documents.length === 0) {
      setErrorMessage('No documents are indexed yet. Upload or ingest a document in Corpus & Chunks first.');
      return;
    }
    if (selectedDocIds.length === 0) {
      setErrorMessage('Select at least one active document in the left pane.');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
    pendingAnswerRef.current = null;

    setErrorMessage(null);
    setIsRunning(true);
    setLiveStage('embedding');
    setLiveQuery(trimmed);
    setLiveAnswer('');
    setLiveChunks([]);
    setPinnedCitation(null);
    setHighlightedCitation(null);

    let committedFirstToken = false;

    try {
      const trace = await executeRagQuery({
        query: trimmed,
        documentIds: selectedDocIds,
        strategy,
        repository,
        persistTrace: true,
        onStageChange: (stage) => setLiveStage(stage),
        onRetrievedChunks: (chunks) => setLiveChunks(chunks),
        onToken: (_delta, accumulated) => {
          // Paint the very first token immediately without waiting for the next animation frame
          if (!committedFirstToken) {
            committedFirstToken = true;
            setLiveAnswer(accumulated);
            return;
          }
          // Coalesce subsequent high-frequency SSE chunks to 1 React commit per animation frame
          pendingAnswerRef.current = accumulated;
          if (rafIdRef.current === null) {
            rafIdRef.current = requestAnimationFrame(() => {
              rafIdRef.current = null;
              if (pendingAnswerRef.current !== null) {
                setLiveAnswer(pendingAnswerRef.current);
                pendingAnswerRef.current = null;
              }
            });
          }
        },
        signal: controller.signal,
      });

      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
      pendingAnswerRef.current = null;

      // O(1) optimistic trace state update avoids re-reading all 6 DB stores
      onTraceRecorded(trace);
      setSelectedTraceId(trace.id);
      setQueryInput('');
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setErrorMessage('Query execution cancelled.');
      } else {
        setErrorMessage(err instanceof Error ? err.message : 'Query pipeline failed.');
      }
    } finally {
      setIsRunning(false);
      setLiveStage(null);
      abortRef.current = null;
    }
  };

  const handleStopQuery = () => {
    abortRef.current?.abort();
  };

  const handleCopyMarkdown = async (trace: RetrievalTrace) => {
    const sourcesFooter = trace.retrievedChunks
      .map(
        (c) =>
          `[${c.citationIndex}] ${c.documentTitle} (p.${c.pageNumber}${c.sectionHeader ? ` · ${c.sectionHeader}` : ''}) — chunk_id: \`${c.chunkId}\``
      )
      .join('\n');

    const md = `### Query\n${trace.query}\n\n### Answer\n${trace.answer}\n\n### Retrieved Sources\n${sourcesFooter}`;
    await navigator.clipboard.writeText(md);
    setCopiedId(trace.id);
    setTimeout(() => setCopiedId(null), 1800);
  };

  const handleDeleteTrace = async (traceId: string) => {
    await repository.deleteTrace(traceId);
    onTraceDeleted(traceId);
  };

  const latencies = activeTrace?.latencies ?? null;
  const maxStageMs = latencies ? Math.max(latencies.totalMs, 1) : 1;

  return (
    <div className="grid h-full min-h-0 grid-cols-1 lg:grid-cols-[272px_minmax(0,1fr)_372px]">
      {/* LEFT PANE: Active Corpus & Runtime RAG Controls */}
      <aside className="flex min-h-0 flex-col border-b border-zinc-200 bg-zinc-50/70 dark:border-zinc-800 dark:bg-[#111113] lg:border-r lg:border-b-0">
        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          {/* Active Documents */}
          <section aria-labelledby="active-docs-heading">
            <div className="mb-2 flex items-center justify-between">
              <h2
                id="active-docs-heading"
                className="text-xs font-semibold tracking-tight text-zinc-700 dark:text-zinc-300"
              >
                Active Documents
              </h2>
              <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                {selectedDocIds.length}/{documents.length}
              </span>
            </div>

            {documents.length === 0 ? (
              <div className="border border-zinc-200 bg-white p-3 dark:border-zinc-800 dark:bg-[#09090B]">
                <p className="text-xs text-zinc-500 dark:text-zinc-400">
                  No indexed documents in corpus.
                </p>
                <button
                  type="button"
                  onClick={onNavigateToCorpus}
                  className="mt-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-emerald-600 hover:text-emerald-500 dark:text-emerald-400"
                >
                  Open Corpus Inspector
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            ) : (
              <div className="space-y-1">
                {documents.map((doc) => {
                  const checked = selectedDocSet.has(doc.id);
                  return (
                    <label
                      key={doc.id}
                      className={`flex cursor-pointer items-start gap-2.5 border p-2 text-xs transition-colors ${
                        checked
                          ? 'border-zinc-300 bg-white dark:border-zinc-700 dark:bg-[#18181B]'
                          : 'border-transparent hover:bg-zinc-100 dark:hover:bg-zinc-900/60'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleDocSelection(doc.id)}
                        className="mt-0.5 h-3.5 w-3.5 rounded-none border-zinc-400 accent-emerald-600"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="truncate font-medium text-zinc-900 dark:text-zinc-100">
                          {doc.title}
                        </div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[11px] tabular-nums text-zinc-500">
                          <span>{doc.chunkCount} chks</span>
                          <span aria-hidden="true">·</span>
                          <span>{doc.chunkingStrategy}</span>
                          <span aria-hidden="true">·</span>
                          <span>{doc.pageCount}p</span>
                        </div>
                      </div>
                    </label>
                  );
                })}
              </div>
            )}
          </section>

          <hr className="border-zinc-200 dark:border-zinc-800" />

          {/* Runtime RAG Pipeline Controls */}
          <section aria-labelledby="rag-controls-heading" className="space-y-4">
            <div className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-500" aria-hidden="true" />
              <h2
                id="rag-controls-heading"
                className="text-xs font-semibold tracking-tight text-zinc-700 dark:text-zinc-300"
              >
                Retrieval Controls
              </h2>
            </div>

            {/* Retrieval Mode */}
            <div>
              <span className="mb-1.5 block text-xs text-zinc-600 dark:text-zinc-400">
                Retrieval Mode
              </span>
              <div
                role="group"
                aria-label="Retrieval Mode"
                className="grid grid-cols-3 border border-zinc-200 bg-white p-0.5 dark:border-zinc-800 dark:bg-[#09090B]"
              >
                {RETRIEVAL_MODES.map((m) => {
                  const active = strategy.retrievalMode === m.value;
                  return (
                    <button
                      key={m.value}
                      type="button"
                      onClick={() => onStrategyChange({ ...strategy, retrievalMode: m.value })}
                      className={`px-2 py-1.5 text-[11px] font-medium whitespace-nowrap transition-colors ${
                        active
                          ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                          : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100'
                      }`}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Default Chunking Preference (syncs with Corpus ingest) */}
            <div>
              <span className="mb-1.5 block text-xs text-zinc-600 dark:text-zinc-400">
                Chunking Strategy
              </span>
              <div
                role="group"
                aria-label="Chunking Strategy"
                className="grid grid-cols-2 border border-zinc-200 bg-white p-0.5 dark:border-zinc-800 dark:bg-[#09090B]"
              >
                {(['semantic', 'fixed'] as const).map((mode) => {
                  const active = strategy.chunkingStrategy === mode;
                  return (
                    <button
                      key={mode}
                      type="button"
                      onClick={() =>
                        onStrategyChange({
                          ...strategy,
                          chunkingStrategy: mode,
                          chunkSize: mode === 'fixed' ? 512 : 600,
                          chunkOverlap: mode === 'fixed' ? 64 : 100,
                        })
                      }
                      className={`px-2 py-1.5 text-[11px] font-medium capitalize whitespace-nowrap transition-colors ${
                        active
                          ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                          : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100'
                      }`}
                    >
                      {mode === 'semantic' ? 'Semantic' : 'Fixed Size'}
                    </button>
                  );
                })}
              </div>
              {mismatchedChunkingDocs.length > 0 && (
                <div className="mt-2 border border-amber-500/40 bg-amber-500/5 p-2 text-[11px]">
                  <div className="text-amber-800 dark:text-amber-300">
                    {mismatchedChunkingDocs.length} active doc
                    {mismatchedChunkingDocs.length > 1 ? 's' : ''} indexed under{' '}
                    <span className="font-mono">{mismatchedChunkingDocs[0].chunkingStrategy}</span>.
                  </div>
                  <button
                    type="button"
                    disabled={isReindexing || isRunning}
                    onClick={() => void handleSyncChunkingStrategy()}
                    className="mt-1.5 inline-flex w-full items-center justify-center gap-1.5 border border-amber-500/50 bg-white px-2 py-1 font-mono text-[11px] font-medium text-amber-800 hover:bg-amber-500/10 disabled:opacity-50 dark:bg-[#09090B] dark:text-amber-300"
                  >
                    <RefreshCw
                      className={`h-3 w-3 ${isReindexing ? 'animate-spin' : ''}`}
                      aria-hidden="true"
                    />
                    {isReindexing
                      ? reindexStatus ?? 'Re-indexing…'
                      : `Re-index as ${strategy.chunkingStrategy === 'semantic' ? 'Semantic' : 'Fixed 512'}`}
                  </button>
                </div>
              )}
            </div>

            {/* Top-K Slider */}
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor="topk-slider" className="text-zinc-600 dark:text-zinc-400">
                  Top-K Context Chunks
                </label>
                <span className="font-mono text-xs font-medium tabular-nums text-zinc-900 dark:text-zinc-100">
                  K = {strategy.topK}
                </span>
              </div>
              <input
                id="topk-slider"
                type="range"
                min={1}
                max={12}
                step={1}
                value={strategy.topK}
                onChange={(e) =>
                  onStrategyChange({ ...strategy, topK: Number.parseInt(e.target.value, 10) })
                }
                className="w-full accent-zinc-900 dark:accent-zinc-100"
              />
            </div>

            {/* Abstention Threshold */}
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor="abstention-slider" className="text-zinc-600 dark:text-zinc-400">
                  Abstention Threshold
                </label>
                <span className="font-mono text-xs font-medium tabular-nums text-zinc-900 dark:text-zinc-100">
                  {strategy.abstentionThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="abstention-slider"
                type="range"
                min={0}
                max={0.9}
                step={0.05}
                value={strategy.abstentionThreshold}
                onChange={(e) =>
                  onStrategyChange({
                    ...strategy,
                    abstentionThreshold: Number.parseFloat(e.target.value),
                  })
                }
                className="w-full accent-zinc-900 dark:accent-zinc-100"
              />
            </div>

            {/* Cross-Encoder Reranker Toggle */}
            <div className="flex items-center justify-between border border-zinc-200 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-[#09090B]">
              <div>
                <div className="text-xs font-medium text-zinc-900 dark:text-zinc-100">
                  Cross-Encoder Reranker
                </div>
                <div className="text-[11px] text-zinc-500">Zero-token calibrated scoring</div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={strategy.useReranker}
                aria-label="Toggle Cross-Encoder Reranker"
                onClick={() =>
                  onStrategyChange({ ...strategy, useReranker: !strategy.useReranker })
                }
                className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center border transition-colors ${
                  strategy.useReranker
                    ? 'border-emerald-600 bg-emerald-600'
                    : 'border-zinc-300 bg-zinc-200 dark:border-zinc-700 dark:bg-zinc-800'
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 transform bg-white transition-transform ${
                    strategy.useReranker ? 'translate-x-4' : 'translate-x-0.5'
                  }`}
                />
              </button>
            </div>
          </section>

          <hr className="border-zinc-200 dark:border-zinc-800" />

          {/* Persisted Query Traces History */}
          <section aria-labelledby="trace-history-heading">
            <div className="mb-2 flex items-center justify-between">
              <h2
                id="trace-history-heading"
                className="text-xs font-semibold tracking-tight text-zinc-700 dark:text-zinc-300"
              >
                Trace History
              </h2>
              <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                {traces.length}
              </span>
            </div>

            {traces.length === 0 ? (
              <p className="text-xs text-zinc-500">No executed queries recorded yet.</p>
            ) : (
              <div className="space-y-1">
                {traces.map((tr) => {
                  const selected = tr.id === selectedTraceId && !isRunning;
                  return (
                    <div
                      key={tr.id}
                      className={`group flex items-start justify-between gap-1 border p-2 text-xs transition-colors ${
                        selected
                          ? 'border-zinc-400 bg-white dark:border-zinc-600 dark:bg-[#18181B]'
                          : 'border-transparent hover:bg-zinc-100 dark:hover:bg-zinc-900/60'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedTraceId(tr.id);
                          setPinnedCitation(null);
                        }}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="truncate font-medium text-zinc-900 dark:text-zinc-100">
                          {tr.query}
                        </div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[11px] tabular-nums text-zinc-500">
                          <span>{tr.strategy.retrievalMode}</span>
                          <span aria-hidden="true">·</span>
                          <span>{tr.latencies.totalMs}ms</span>
                          <span aria-hidden="true">·</span>
                          <span
                            className={
                              tr.abstained
                                ? 'text-amber-600 dark:text-amber-400'
                                : 'text-emerald-600 dark:text-emerald-400'
                            }
                          >
                            {tr.abstained ? 'abstained' : `${tr.topConfidenceScore.toFixed(2)}`}
                          </span>
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDeleteTrace(tr.id)}
                        aria-label={`Delete trace "${tr.query}"`}
                        className="p-1 text-zinc-400 opacity-0 transition-opacity hover:text-red-500 group-hover:opacity-100 focus:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      </aside>

      {/* CENTER PANE: Streaming Grounded Q&A */}
      <section className="flex min-h-0 flex-col bg-white dark:bg-[#09090B]">
        <div className="flex-1 overflow-y-auto p-6">
          {errorMessage && (
            <div
              role="alert"
              className="mb-4 flex items-start gap-2.5 border border-red-500/40 bg-red-500/5 px-3.5 py-2.5 text-xs text-red-700 dark:text-red-300"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" aria-hidden="true" />
              <div className="flex-1">{errorMessage}</div>
              <button
                type="button"
                onClick={() => setErrorMessage(null)}
                className="font-mono text-[11px] underline"
              >
                Dismiss
              </button>
            </div>
          )}

          {/* Live Streaming Execution View */}
          {isRunning ? (
            <div className="mx-auto max-w-3xl space-y-4">
              <div className="border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-[#111113]">
                <div className="font-mono text-[11px] text-zinc-500">Active Query</div>
                <div className="mt-1 text-sm font-medium text-zinc-950 dark:text-zinc-50">
                  {liveQuery}
                </div>
              </div>

              <div className="flex items-center justify-between border border-zinc-200 px-4 py-2.5 dark:border-zinc-800">
                <div className="flex items-center gap-3 font-mono text-xs">
                  <span className="font-medium text-emerald-600 dark:text-emerald-400">
                    Stage: {liveStage ?? 'initializing'}
                  </span>
                  <span className="text-zinc-400" aria-hidden="true">·</span>
                  <span className="tabular-nums text-zinc-500">
                    {liveChunks.length} candidate chunks inspected
                  </span>
                </div>
                <button
                  type="button"
                  onClick={handleStopQuery}
                  className="inline-flex items-center gap-1.5 border border-red-500/40 px-2.5 py-1 text-xs font-medium text-red-600 hover:bg-red-500/10 dark:text-red-400"
                >
                  <Square className="h-3 w-3" aria-hidden="true" />
                  Abort
                </button>
              </div>

              <div className="border border-zinc-200 p-5 dark:border-zinc-800">
                {liveAnswer ? (
                  <CitationMarkdown
                    content={liveAnswer}
                    chunks={liveChunks}
                    activeCitationIndex={activeCitation}
                    onCitationHover={setHighlightedCitation}
                    onCitationClick={scrollToCitationChunk}
                  />
                ) : (
                  <div className="font-mono text-xs text-zinc-500">
                    Awaiting first grounded token from Gemini stream…
                  </div>
                )}
              </div>
            </div>
          ) : activeTrace ? (
            /* Selected Trace Grounded Output */
            <div className="mx-auto max-w-3xl space-y-4">
              <div className="flex items-start justify-between gap-4 border-b border-zinc-200 pb-4 dark:border-zinc-800">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] tabular-nums text-zinc-500">
                    <span>{activeTrace.id}</span>
                    <span aria-hidden="true">·</span>
                    <span>{activeTrace.strategy.retrievalMode.toUpperCase()}</span>
                    <span aria-hidden="true">·</span>
                    <span>{activeTrace.strategy.chunkingStrategy}</span>
                    <span aria-hidden="true">·</span>
                    <span>Top-{activeTrace.strategy.topK}</span>
                    <span aria-hidden="true">·</span>
                    <span>{activeTrace.strategy.useReranker ? 'Reranked' : 'No Rerank'}</span>
                    {activeTrace.routedModel && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-zinc-700 dark:text-zinc-300">
                          {activeTrace.routedModel}
                        </span>
                      </>
                    )}
                    {activeTrace.routedVia && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-emerald-600 dark:text-emerald-400">
                          via {activeTrace.routedVia}
                        </span>
                      </>
                    )}
                    <span aria-hidden="true">·</span>
                    <span>{new Date(activeTrace.createdAt).toLocaleTimeString()}</span>
                  </div>
                  <h2 className="mt-1.5 text-base font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                    {activeTrace.query}
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => handleCopyMarkdown(activeTrace)}
                  className="inline-flex shrink-0 items-center gap-1.5 border border-zinc-200 px-2.5 py-1.5 text-xs font-medium text-zinc-700 transition-colors hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-900"
                >
                  {copiedId === activeTrace.id ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      Copy Markdown
                    </>
                  )}
                </button>
              </div>

              {activeTrace.abstained && (
                <div
                  role="status"
                  className="flex items-start gap-3 border border-amber-500/40 bg-amber-500/5 px-4 py-3 text-xs"
                >
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-amber-500"
                    aria-hidden="true"
                  />
                  <div>
                    <div className="font-semibold text-amber-700 dark:text-amber-300">
                      Deterministic Abstention Triggered
                    </div>
                    <p className="mt-0.5 text-amber-800/90 dark:text-amber-200/80">
                      {activeTrace.abstentionReason}
                    </p>
                  </div>
                </div>
              )}

              <div className="border border-zinc-200 bg-zinc-50/40 p-5 dark:border-zinc-800 dark:bg-[#111113]/60">
                <CitationMarkdown
                  content={activeTrace.answer}
                  chunks={activeTrace.retrievedChunks}
                  activeCitationIndex={activeCitation}
                  onCitationHover={setHighlightedCitation}
                  onCitationClick={scrollToCitationChunk}
                />

                {activeTrace.citedChunkIndices.length > 0 && (
                  <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-zinc-200 pt-3 text-xs text-zinc-500 dark:border-zinc-800">
                    <span>Inline citations:</span>
                    {activeTrace.citedChunkIndices.map((idx) => {
                      const chunk = activeTraceChunkMap.get(idx);
                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => scrollToCitationChunk(idx)}
                          className="font-mono text-[11px] text-zinc-700 underline decoration-zinc-400 underline-offset-2 hover:text-emerald-600 dark:text-zinc-300 dark:hover:text-emerald-400"
                        >
                          [{idx}] p.{chunk?.pageNumber ?? '?'}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          ) : (
            /* Clean Empty State — Zero fake chat history */
            <div className="flex h-full flex-col items-center justify-center text-center">
              <div className="max-w-md space-y-3">
                <div className="mx-auto flex h-10 w-10 items-center justify-center border border-zinc-200 bg-zinc-50 dark:border-zinc-800 dark:bg-[#111113]">
                  <FileText className="h-4 w-4 text-zinc-500" aria-hidden="true" />
                </div>
                <h2 className="text-base font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                  {documents.length === 0
                    ? 'Index a Document to Begin Retrieval'
                    : 'Ready for Grounded Retrieval'}
                </h2>
                <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                  {documents.length === 0
                    ? 'Upload a PDF, Markdown, or Text document in Corpus & Chunks (or load the sample technical specification) to generate real embeddings and inspect live retrieval traces.'
                    : 'Enter a technical question below to stream a strictly cited answer. Every embedding latency, BM25/cosine/RRF score, reranker rationale, and token count is recorded in the right-hand trace inspector.'}
                </p>
                {documents.length === 0 && (
                  <div className="pt-1">
                    <button
                      type="button"
                      onClick={onNavigateToCorpus}
                      className="inline-flex items-center gap-2 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
                    >
                      Go to Corpus &amp; Chunks
                      <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Bottom Query Composer */}
        <form
          onSubmit={handleRunQuery}
          className="border-t border-zinc-200 bg-zinc-50/60 p-4 dark:border-zinc-800 dark:bg-[#111113]"
        >
          <div className="mx-auto flex max-w-3xl items-end gap-2">
            <div className="flex-1">
              <label htmlFor="rag-query-input" className="sr-only">
                Ask a grounded question over selected documents
              </label>
              <textarea
                id="rag-query-input"
                rows={2}
                value={queryInput}
                onChange={(e) => setQueryInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void handleRunQuery();
                  }
                }}
                placeholder={
                  documents.length === 0
                    ? 'Index a document first to run hybrid retrieval…'
                    : 'Ask a grounded question across active documents (Enter to run, Shift+Enter for newline)…'
                }
                className="w-full resize-none border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-950 placeholder:text-zinc-400 focus:border-zinc-500 focus:outline-none dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-zinc-500"
              />
            </div>
            {isRunning ? (
              <button
                type="button"
                onClick={handleStopQuery}
                className="inline-flex h-10 shrink-0 items-center gap-1.5 border border-red-500/60 bg-red-500/10 px-4 text-xs font-medium whitespace-nowrap text-red-600 hover:bg-red-500/20 dark:text-red-400"
              >
                <Square className="h-3.5 w-3.5" aria-hidden="true" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={documents.length === 0}
                className="inline-flex h-10 shrink-0 items-center gap-1.5 bg-zinc-900 px-4 text-xs font-medium whitespace-nowrap text-white transition-colors hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                Run Query
              </button>
            )}
          </div>
        </form>
      </section>

      {/* RIGHT PANE: Real-Time Observability Trace Inspector */}
      <aside className="flex min-h-0 flex-col border-t border-zinc-200 bg-zinc-50/70 dark:border-zinc-800 dark:bg-[#111113] lg:border-t-0 lg:border-l">
        <div className="border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200">
              Observability Trace
            </h2>
            {activeTrace && !isRunning && (
              <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                Top Score {activeTrace.topConfidenceScore.toFixed(3)}
              </span>
            )}
          </div>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          {/* Stage Latency Waterfall */}
          <section aria-labelledby="latency-waterfall-heading">
            <div className="mb-2 flex items-center justify-between">
              <h3
                id="latency-waterfall-heading"
                className="text-xs font-medium text-zinc-600 dark:text-zinc-400"
              >
                Stage Latency Waterfall
              </h3>
              <span className="font-mono text-xs font-medium tabular-nums text-zinc-900 dark:text-zinc-100">
                {latencies ? formatLatencyMs(latencies.totalMs) : '—'}
              </span>
            </div>

            <div className="space-y-2 border border-zinc-200 bg-white p-3 dark:border-zinc-800 dark:bg-[#09090B]">
              {[
                { label: 'Embed', ms: latencies?.embedMs ?? 0, tone: 'bg-zinc-500' },
                { label: 'Retrieve', ms: latencies?.retrieveMs ?? 0, tone: 'bg-emerald-600' },
                { label: 'Rerank', ms: latencies?.rerankMs ?? 0, tone: 'bg-amber-500' },
                { label: 'TTFT', ms: latencies?.ttftMs ?? 0, tone: 'bg-sky-500' },
                { label: 'Total', ms: latencies?.totalMs ?? 0, tone: 'bg-zinc-900 dark:bg-zinc-200' },
              ].map((stage) => {
                const widthPct = latencies ? Math.max(stage.ms > 0 ? 4 : 0, Math.min(100, (stage.ms / maxStageMs) * 100)) : 0;
                return (
                  <div key={stage.label} className="grid grid-cols-[64px_1fr_54px] items-center gap-2 text-xs">
                    <span className="font-mono text-[11px] text-zinc-500">{stage.label}</span>
                    <div className="h-1.5 w-full bg-zinc-100 dark:bg-zinc-900">
                      <div
                        className={`h-full transition-all duration-200 ${stage.tone}`}
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                    <span className="text-right font-mono text-[11px] tabular-nums text-zinc-700 dark:text-zinc-300">
                      {latencies ? formatLatencyMs(stage.ms) : '—'}
                    </span>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Token & Cost Breakdown */}
          {activeTrace && !isRunning && (
            <section aria-label="Token usage breakdown">
              <div className="grid grid-cols-4 gap-px border border-zinc-200 bg-zinc-200 dark:border-zinc-800 dark:bg-zinc-800">
                {[
                  { label: 'Embed', val: activeTrace.usage.embeddingTokens.toLocaleString() },
                  { label: 'Prompt', val: activeTrace.usage.promptTokens.toLocaleString() },
                  { label: 'Output', val: activeTrace.usage.completionTokens.toLocaleString() },
                  { label: 'Est. USD', val: `$${activeTrace.usage.estimatedCostUsd.toFixed(5)}` },
                ].map((stat) => (
                  <div key={stat.label} className="bg-white p-2 dark:bg-[#09090B]">
                    <div className="text-[10px] text-zinc-500">{stat.label}</div>
                    <div className="mt-0.5 font-mono text-xs font-medium tabular-nums text-zinc-900 dark:text-zinc-100">
                      {stat.val}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Ranked Retrieved Chunks */}
          <section aria-labelledby="retrieved-chunks-heading">
            <div className="mb-2 flex items-center justify-between">
              <h3
                id="retrieved-chunks-heading"
                className="text-xs font-medium text-zinc-600 dark:text-zinc-400"
              >
                Ranked Retrieved Chunks
              </h3>
              <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                {displayedChunks.length} chunks
              </span>
            </div>

            {displayedChunks.length === 0 ? (
              <div className="border border-zinc-200 bg-white p-4 text-xs text-zinc-500 dark:border-zinc-800 dark:bg-[#09090B]">
                Run a query to inspect ranked chunks, hybrid RRF scores, and cross-encoder rationales.
              </div>
            ) : (
              <div className="space-y-2.5">
                {displayedChunks.map((chunk) => {
                  const isHighlighted = activeCitation === chunk.citationIndex;
                  const isExpanded = expandedChunkIds.has(chunk.chunkId);
                  return (
                    <div
                      key={chunk.chunkId}
                      ref={(el) => {
                        if (el) chunkRefs.current.set(chunk.citationIndex, el);
                        else chunkRefs.current.delete(chunk.citationIndex);
                      }}
                      onClick={() =>
                        setPinnedCitation((prev) =>
                          prev === chunk.citationIndex ? null : chunk.citationIndex
                        )
                      }
                      className={`cursor-pointer border p-3 transition-colors ${
                        isHighlighted
                          ? 'border-emerald-500 bg-emerald-500/5 dark:bg-emerald-500/10'
                          : 'border-zinc-200 bg-white hover:border-zinc-300 dark:border-zinc-800 dark:bg-[#09090B] dark:hover:border-zinc-700'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5 font-mono text-[11px]">
                            <span className="font-semibold text-emerald-600 dark:text-emerald-400">
                              [{chunk.citationIndex}]
                            </span>
                            <span className="truncate text-zinc-700 dark:text-zinc-300">
                              {chunk.chunkId}
                            </span>
                            <span className="text-zinc-400" aria-hidden="true">·</span>
                            <span className="tabular-nums text-zinc-500">p.{chunk.pageNumber}</span>
                          </div>
                          {chunk.sectionHeader && (
                            <div className="mt-0.5 truncate text-[11px] font-medium text-zinc-600 dark:text-zinc-400">
                              {chunk.sectionHeader}
                            </div>
                          )}
                        </div>
                        <span className="shrink-0 font-mono text-xs font-semibold tabular-nums text-zinc-900 dark:text-zinc-100">
                          {chunk.effectiveScore.toFixed(3)}
                        </span>
                      </div>

                      {/* Exact Score Matrix */}
                      <div className="mt-2 grid grid-cols-4 gap-1 border-y border-zinc-100 py-1.5 font-mono text-[10px] tabular-nums dark:border-zinc-800/80">
                        <div>
                          <span className="text-zinc-500">cos </span>
                          <span className="text-zinc-800 dark:text-zinc-200">
                            {chunk.cosineScore !== null ? chunk.cosineScore.toFixed(3) : '—'}
                          </span>
                        </div>
                        <div>
                          <span className="text-zinc-500">bm25 </span>
                          <span className="text-zinc-800 dark:text-zinc-200">
                            {chunk.bm25Score !== null ? chunk.bm25Score.toFixed(2) : '—'}
                          </span>
                        </div>
                        <div>
                          <span className="text-zinc-500">rrf </span>
                          <span className="text-zinc-800 dark:text-zinc-200">
                            {chunk.rrfScore !== null ? chunk.rrfScore.toFixed(4) : '—'}
                          </span>
                        </div>
                        <div>
                          <span className="text-zinc-500">rrk </span>
                          <span
                            className={
                              chunk.rerankScore !== null
                                ? chunk.rerankScore >= strategy.abstentionThreshold
                                  ? 'text-emerald-600 dark:text-emerald-400'
                                  : 'text-amber-600 dark:text-amber-400'
                                : 'text-zinc-500'
                            }
                          >
                            {chunk.rerankScore !== null ? chunk.rerankScore.toFixed(3) : '—'}
                          </span>
                        </div>
                      </div>

                      {chunk.rerankRationale && (
                        <div className="mt-2 text-[11px] text-zinc-600 dark:text-zinc-400">
                          <span className="font-medium text-zinc-700 dark:text-zinc-300">Rerank: </span>
                          {chunk.rerankRationale}
                        </div>
                      )}

                      <p
                        className={`mt-2 whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-zinc-700 dark:text-zinc-300 ${
                          isExpanded ? '' : 'line-clamp-5'
                        }`}
                      >
                        {chunk.content}
                      </p>
                      {chunk.content.length > 260 && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleChunkExpand(chunk.chunkId);
                          }}
                          className="mt-1.5 font-mono text-[10px] text-zinc-500 underline underline-offset-2 hover:text-zinc-900 dark:hover:text-zinc-200"
                        >
                          {isExpanded ? 'Collapse chunk' : 'Expand full chunk'}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      </aside>
    </div>
  );
}
