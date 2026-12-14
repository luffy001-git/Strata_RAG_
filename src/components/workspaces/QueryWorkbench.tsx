import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  FileUp,
  Maximize2,
  Minimize2,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Square,
  Trash2,
  Waypoints,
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
import { CopyButton } from '../telemetry/CopyButton';
import {
  ExecutionPipelineStrip,
  type PipelineStageNode,
} from '../telemetry/ExecutionPipelineStrip';
import { ProportionalWaterfallBar } from '../telemetry/ProportionalWaterfallBar';
import {
  RelevancePill,
  ScoreBreakdownMeters,
} from '../telemetry/ScoreBreakdownMeters';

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
  onNavigateToRouter: () => void;
}

const RETRIEVAL_MODES: Array<{ value: RetrievalMode; label: string }> = [
  { value: 'dense', label: 'Dense' },
  { value: 'bm25', label: 'BM25' },
  { value: 'hybrid', label: 'Hybrid RRF' },
];

type LiveStageKey = 'embedding' | 'retrieving' | 'reranking' | 'generating';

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
  onNavigateToRouter,
}: QueryWorkbenchProps) {
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [queryInput, setQueryInput] = useState('');
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);

  // Collapsible side rails & Focus Mode
  const [leftCollapsed, setLeftCollapsed] = useState(false);
  const [rightCollapsed, setRightCollapsed] = useState(false);
  const [focusMode, setFocusMode] = useState(false);

  // Live streaming query state + per-stage real ms telemetry
  const [isRunning, setIsRunning] = useState(false);
  const [liveStage, setLiveStage] = useState<LiveStageKey | null>(null);
  const [liveStageMs, setLiveStageMs] = useState<Partial<Record<LiveStageKey, number>>>({});
  const [liveQuery, setLiveQuery] = useState('');
  const [liveAnswer, setLiveAnswer] = useState('');
  const [liveChunks, setLiveChunks] = useState<RetrievedChunk[]>([]);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isReindexing, setIsReindexing] = useState(false);
  const [reindexStatus, setReindexStatus] = useState<string | null>(null);

  // Interactive citation inspection state
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [pinnedCitation, setPinnedCitation] = useState<number | null>(null);
  const [pulsingCitation, setPulsingCitation] = useState<number | null>(null);
  const [expandedChunkIds, setExpandedChunkIds] = useState<Set<string>>(() => new Set());

  const abortRef = useRef<AbortController | null>(null);
  const chunkRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const queryInputRef = useRef<HTMLTextAreaElement | null>(null);
  const pendingAnswerRef = useRef<string | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const stageTimingRef = useRef<{ stage: LiveStageKey | null; startedAt: number }>({
    stage: null,
    startedAt: 0,
  });
  const pulseTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (rafIdRef.current !== null) cancelAnimationFrame(rafIdRef.current);
      if (pulseTimerRef.current !== null) window.clearTimeout(pulseTimerRef.current);
    };
  }, []);

  // Keyboard shortcuts: `/` focuses query input, `Esc` clears focus mode / pinned citation
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isTyping =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);

      if (e.key === '/' && !isTyping && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        queryInputRef.current?.focus();
      } else if (e.key === 'Escape' && !isTyping) {
        if (pinnedCitation !== null) {
          setPinnedCitation(null);
        } else if (focusMode) {
          setFocusMode(false);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [focusMode, pinnedCitation]);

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

  const showLeftRail = !focusMode && !leftCollapsed;
  const showRightRail = !focusMode && !rightCollapsed;

  const scrollToCitationChunk = (citationIndex: number) => {
    setPinnedCitation(citationIndex);
    // Ensure right trace inspector is visible so smooth scroll lands on the chunk
    if (focusMode) setFocusMode(false);
    if (rightCollapsed) setRightCollapsed(false);

    window.requestAnimationFrame(() => {
      const el = chunkRefs.current.get(citationIndex);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
      setPulsingCitation(citationIndex);
      if (pulseTimerRef.current !== null) window.clearTimeout(pulseTimerRef.current);
      pulseTimerRef.current = window.setTimeout(() => setPulsingCitation(null), 1150);
    });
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

  const executeQueryText = async (rawText: string) => {
    const trimmed = rawText.trim();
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
    setLiveStageMs({});
    stageTimingRef.current = { stage: 'embedding', startedAt: performance.now() };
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
        onStageChange: (nextStage) => {
          const now = performance.now();
          const prev = stageTimingRef.current;
          if (prev.stage && prev.stage !== nextStage) {
            const elapsed = Math.max(0.1, now - prev.startedAt);
            const prevStage = prev.stage;
            setLiveStageMs((map) => ({ ...map, [prevStage]: elapsed }));
          }
          stageTimingRef.current = { stage: nextStage, startedAt: now };
          setLiveStage(nextStage);
        },
        onRetrievedChunks: (chunks) => setLiveChunks(chunks),
        onToken: (_delta, accumulated) => {
          if (!committedFirstToken) {
            committedFirstToken = true;
            setLiveAnswer(accumulated);
            return;
          }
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
      stageTimingRef.current = { stage: null, startedAt: 0 };
      abortRef.current = null;
    }
  };

  const handleRunQuery = async (e?: React.FormEvent) => {
    e?.preventDefault();
    await executeQueryText(queryInput);
  };

  const handleStopQuery = () => {
    abortRef.current?.abort();
  };

  const buildTraceMarkdown = (trace: RetrievalTrace): string => {
    const sourcesFooter = trace.retrievedChunks
      .map(
        (c) =>
          `[${c.citationIndex}] ${c.documentTitle} (p.${c.pageNumber}${c.sectionHeader ? ` · ${c.sectionHeader}` : ''}) — chunk_id: \`${c.chunkId}\``
      )
      .join('\n');
    return `### Query\n${trace.query}\n\n### Answer\n${trace.answer}\n\n### Retrieved Sources\n${sourcesFooter}`;
  };

  const handleDeleteTrace = async (traceId: string) => {
    await repository.deleteTrace(traceId);
    onTraceDeleted(traceId);
  };

  const livePipelineNodes = useMemo<PipelineStageNode[]>(() => {
    const order: Array<{ key: LiveStageKey; label: string }> = [
      { key: 'embedding', label: 'Embed' },
      { key: 'retrieving', label: strategy.retrievalMode === 'hybrid' ? 'Hybrid Search' : strategy.retrievalMode === 'bm25' ? 'BM25 Search' : 'Dense Search' },
      { key: 'reranking', label: 'Rerank' },
      { key: 'generating', label: 'Grounded Stream' },
    ];
    const activeIdx = liveStage ? order.findIndex((o) => o.key === liveStage) : -1;

    return order.map((item, idx) => {
      if (item.key === 'reranking' && !strategy.useReranker) {
        return { id: item.key, label: item.label, status: 'skipped' };
      }
      if (activeIdx === idx) {
        return { id: item.key, label: item.label, status: 'active' };
      }
      if (activeIdx > idx) {
        return {
          id: item.key,
          label: item.label,
          status: 'done',
          latencyMs: liveStageMs[item.key] ?? null,
        };
      }
      return { id: item.key, label: item.label, status: 'pending' };
    });
  }, [liveStage, liveStageMs, strategy.retrievalMode, strategy.useReranker]);

  const completedTraceNodes = useMemo<PipelineStageNode[] | null>(() => {
    if (!activeTrace) return null;
    return [
      {
        id: 'embed',
        label: 'Embed',
        status: 'done',
        latencyMs: activeTrace.latencies.embedMs,
      },
      {
        id: 'retrieve',
        label:
          activeTrace.strategy.retrievalMode === 'hybrid'
            ? 'Hybrid Search'
            : activeTrace.strategy.retrievalMode === 'bm25'
              ? 'BM25 Search'
              : 'Dense Search',
        status: 'done',
        latencyMs: activeTrace.latencies.retrieveMs,
      },
      {
        id: 'rerank',
        label: 'Rerank',
        status: activeTrace.strategy.useReranker ? 'done' : 'skipped',
        latencyMs: activeTrace.strategy.useReranker ? activeTrace.latencies.rerankMs : null,
      },
      {
        id: 'stream',
        label: activeTrace.abstained ? 'Abstained' : 'Grounded Stream',
        status: activeTrace.abstained ? 'error' : 'done',
        latencyMs: activeTrace.latencies.ttftMs,
      },
    ];
  }, [activeTrace]);

  const diagnosticPrompts = useMemo(() => {
    const firstDoc = documents.find((d) => selectedDocSet.has(d.id)) ?? documents[0];
    if (!firstDoc) return [];
    const title = firstDoc.title.length > 42 ? `${firstDoc.title.slice(0, 42)}…` : firstDoc.title;
    return [
      {
        label: 'Core Summary',
        query: `Summarize the primary conclusions and key sections covered in "${title}" with exact inline citations.`,
      },
      {
        label: 'Quantitative Check',
        query: `List any specific numerical parameters, thresholds, dates, or measurements stated in "${title}".`,
      },
      {
        label: 'Abstention Probe',
        query: `What pricing tiers or Arctic deployment SLAs are specified in "${title}"?`,
      },
    ];
  }, [documents, selectedDocSet]);

  const latencies = activeTrace?.latencies ?? null;

  const gridColsClass =
    showLeftRail && showRightRail
      ? 'lg:grid-cols-[280px_minmax(0,1fr)_390px]'
      : showLeftRail && !showRightRail
        ? 'lg:grid-cols-[280px_minmax(0,1fr)]'
        : !showLeftRail && showRightRail
          ? 'lg:grid-cols-[minmax(0,1fr)_390px]'
          : 'lg:grid-cols-1';

  return (
    <div className={`grid h-full min-h-0 grid-cols-1 ${gridColsClass}`}>
      {/* LEFT PANE: Active Corpus & Runtime RAG Controls */}
      {showLeftRail && (
        <aside className="glass-rail flex min-h-0 flex-col border-b border-[#E6E4DD] dark:border-white/[0.08] lg:border-r lg:border-b-0">
          <div className="flex-1 space-y-5 overflow-y-auto p-5">
            {/* Active Documents */}
            <section aria-labelledby="active-docs-heading">
              <div className="mb-2.5 flex items-center justify-between">
                <h2
                  id="active-docs-heading"
                  className="text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200"
                >
                  Active Documents
                </h2>
                <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                  {selectedDocIds.length}/{documents.length}
                </span>
              </div>

              {documents.length === 0 ? (
                <div className="inset-well rounded-xl p-3.5">
                  <p className="text-xs text-zinc-500 dark:text-zinc-400">
                    No indexed documents in corpus yet.
                  </p>
                  <button
                    type="button"
                    onClick={onNavigateToCorpus}
                    className="mt-2.5 inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-amber-600 transition-colors hover:text-amber-500 dark:text-amber-400"
                  >
                    Open Corpus Inspector
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              ) : (
                <div className="space-y-1.5">
                  {documents.map((doc) => {
                    const checked = selectedDocSet.has(doc.id);
                    return (
                      <label
                        key={doc.id}
                        className={`flex cursor-pointer items-start gap-2.5 rounded-lg border p-2.5 text-xs transition-all duration-150 ${
                          checked
                            ? 'border-amber-500/35 bg-white shadow-xs dark:border-amber-500/30 dark:bg-white/[0.05]'
                            : 'border-transparent hover:bg-zinc-200/50 dark:hover:bg-white/[0.03]'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleDocSelection(doc.id)}
                          className="mt-0.5 h-3.5 w-3.5 rounded accent-amber-500"
                        />
                        <div className="min-w-0 flex-1">
                          <div className="truncate font-medium text-zinc-900 dark:text-zinc-100">
                            {doc.title}
                          </div>
                          <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-zinc-500 dark:text-zinc-400">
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

            <hr className="border-[#E6E4DD] dark:border-white/[0.07]" />

            {/* Runtime RAG Pipeline Controls */}
            <section aria-labelledby="rag-controls-heading" className="space-y-4">
              <div className="flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5 text-amber-500" aria-hidden="true" />
                <h2
                  id="rag-controls-heading"
                  className="text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200"
                >
                  Retrieval Controls
                </h2>
              </div>

              {/* Retrieval Mode */}
              <div>
                <span className="mb-1.5 block text-[11px] font-medium text-zinc-600 dark:text-zinc-400">
                  Retrieval Mode
                </span>
                <div
                  role="group"
                  aria-label="Retrieval Mode"
                  className="inset-well grid grid-cols-3 gap-0.5 rounded-lg p-1"
                >
                  {RETRIEVAL_MODES.map((m) => {
                    const active = strategy.retrievalMode === m.value;
                    return (
                      <button
                        key={m.value}
                        type="button"
                        onClick={() => onStrategyChange({ ...strategy, retrievalMode: m.value })}
                        className={`cursor-pointer rounded-md px-2 py-1.5 text-[11px] font-medium whitespace-nowrap transition-all duration-150 ${
                          active
                            ? 'bg-amber-500 text-zinc-950 shadow-xs'
                            : 'text-zinc-600 hover:text-zinc-950 dark:text-zinc-400 dark:hover:text-zinc-100'
                        }`}
                      >
                        {m.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Chunking Strategy */}
              <div>
                <span className="mb-1.5 block text-[11px] font-medium text-zinc-600 dark:text-zinc-400">
                  Chunking Strategy
                </span>
                <div
                  role="group"
                  aria-label="Chunking Strategy"
                  className="inset-well grid grid-cols-2 gap-0.5 rounded-lg p-1"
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
                        className={`cursor-pointer rounded-md px-2 py-1.5 text-[11px] font-medium whitespace-nowrap transition-all duration-150 ${
                          active
                            ? 'bg-amber-500 text-zinc-950 shadow-xs'
                            : 'text-zinc-600 hover:text-zinc-950 dark:text-zinc-400 dark:hover:text-zinc-100'
                        }`}
                      >
                        {mode === 'semantic' ? 'Semantic' : 'Fixed Size'}
                      </button>
                    );
                  })}
                </div>
                {mismatchedChunkingDocs.length > 0 && (
                  <div className="mt-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px]">
                    <div className="text-amber-800 dark:text-amber-200">
                      {mismatchedChunkingDocs.length} active doc
                      {mismatchedChunkingDocs.length > 1 ? 's' : ''} indexed under{' '}
                      <span className="font-mono font-semibold">{mismatchedChunkingDocs[0].chunkingStrategy}</span>.
                    </div>
                    <button
                      type="button"
                      disabled={isReindexing || isRunning}
                      onClick={() => void handleSyncChunkingStrategy()}
                      className="mt-2 inline-flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-md border border-amber-500/50 bg-white px-2.5 py-1.5 font-mono text-[11px] font-medium text-amber-800 transition-colors hover:bg-amber-500/15 disabled:opacity-50 dark:bg-black/40 dark:text-amber-300"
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
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <label htmlFor="topk-slider" className="text-zinc-600 dark:text-zinc-400">
                    Top-K Context Chunks
                  </label>
                  <span className="font-mono text-xs font-semibold tabular-nums text-amber-600 dark:text-amber-400">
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
                  className="w-full cursor-pointer"
                />
              </div>

              {/* Abstention Threshold */}
              <div>
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <label htmlFor="abstention-slider" className="text-zinc-600 dark:text-zinc-400">
                    Abstention Threshold
                  </label>
                  <span className="font-mono text-xs font-semibold tabular-nums text-amber-600 dark:text-amber-400">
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
                  className="w-full cursor-pointer"
                />
              </div>

              {/* Cross-Encoder Reranker Toggle */}
              <div className="inset-well flex items-center justify-between rounded-xl px-3.5 py-2.5">
                <div>
                  <div className="text-xs font-medium text-zinc-900 dark:text-zinc-100">
                    Cross-Encoder Reranker
                  </div>
                  <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                    Calibrated passage scoring
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={strategy.useReranker}
                  aria-label="Toggle Cross-Encoder Reranker"
                  onClick={() =>
                    onStrategyChange({ ...strategy, useReranker: !strategy.useReranker })
                  }
                  className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors ${
                    strategy.useReranker
                      ? 'border-amber-500 bg-amber-500'
                      : 'border-zinc-300 bg-zinc-200 dark:border-white/[0.12] dark:bg-white/[0.08]'
                  }`}
                >
                  <span
                    className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow-xs transition-transform ${
                      strategy.useReranker ? 'translate-x-4' : 'translate-x-0.5'
                    }`}
                  />
                </button>
              </div>
            </section>

            <hr className="border-[#E6E4DD] dark:border-white/[0.07]" />

            {/* Persisted Query Traces History */}
            <section aria-labelledby="trace-history-heading">
              <div className="mb-2.5 flex items-center justify-between">
                <h2
                  id="trace-history-heading"
                  className="text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200"
                >
                  Trace History
                </h2>
                <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                  {traces.length}
                </span>
              </div>

              {traces.length === 0 ? (
                <p className="text-xs text-zinc-500 dark:text-zinc-400">
                  No executed queries recorded yet.
                </p>
              ) : (
                <div className="space-y-1">
                  {traces.map((tr) => {
                    const selected = tr.id === selectedTraceId && !isRunning;
                    return (
                      <div
                        key={tr.id}
                        className={`group flex items-start justify-between gap-1 rounded-lg border p-2.5 text-xs transition-all duration-150 ${
                          selected
                            ? 'border-amber-500/40 bg-white shadow-xs dark:border-amber-500/35 dark:bg-white/[0.05]'
                            : 'border-transparent hover:bg-zinc-200/50 dark:hover:bg-white/[0.03]'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedTraceId(tr.id);
                            setPinnedCitation(null);
                          }}
                          className="min-w-0 flex-1 cursor-pointer text-left"
                        >
                          <div className="truncate font-medium text-zinc-900 dark:text-zinc-100">
                            {tr.query}
                          </div>
                          <div className="mt-1 flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-zinc-500 dark:text-zinc-400">
                            <span>{tr.strategy.retrievalMode}</span>
                            <span aria-hidden="true">·</span>
                            <span>{tr.latencies.totalMs}ms</span>
                            <span aria-hidden="true">·</span>
                            <span
                              className={
                                tr.abstained
                                  ? 'text-rose-600 dark:text-rose-400'
                                  : 'text-emerald-600 dark:text-emerald-400'
                              }
                            >
                              {tr.abstained ? 'abstained' : tr.topConfidenceScore.toFixed(2)}
                            </span>
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteTrace(tr.id)}
                          aria-label={`Delete trace "${tr.query}"`}
                          className="cursor-pointer rounded-md p-1 text-zinc-400 opacity-0 transition-opacity hover:bg-rose-500/10 hover:text-rose-500 group-hover:opacity-100 focus:opacity-100"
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
      )}

      {/* CENTER PANE: Streaming Grounded Q&A */}
      <section className="flex min-h-0 flex-col">
        {/* Compact Workspace Layout Controls Toolbar */}
        <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#E6E4DD] px-4 dark:border-white/[0.07]">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                if (focusMode) {
                  setFocusMode(false);
                  setLeftCollapsed(false);
                } else {
                  setLeftCollapsed((v) => !v);
                }
              }}
              aria-label={showLeftRail ? 'Collapse controls rail' : 'Expand controls rail'}
              title={showLeftRail ? 'Collapse left controls' : 'Show left controls'}
              className="hidden cursor-pointer items-center gap-1.5 rounded-md px-2 py-1 text-[11px] font-medium text-zinc-600 transition-colors hover:bg-zinc-200/60 hover:text-zinc-950 dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100 lg:inline-flex"
            >
              {showLeftRail ? (
                <PanelLeftClose className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <PanelLeftOpen className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>Controls</span>
            </button>

            <span className="hidden font-mono text-[11px] tabular-nums text-zinc-400 dark:text-zinc-500 sm:inline">
              {strategy.retrievalMode.toUpperCase()} · K={strategy.topK} ·{' '}
              {strategy.useReranker ? 'Reranker On' : 'Reranker Off'}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setFocusMode((v) => !v)}
              aria-pressed={focusMode}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium whitespace-nowrap transition-all duration-150 ${
                focusMode
                  ? 'border-amber-500/40 bg-amber-500/14 text-amber-800 dark:text-amber-300'
                  : 'border-transparent text-zinc-600 hover:bg-zinc-200/60 hover:text-zinc-950 dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100'
              }`}
            >
              {focusMode ? (
                <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>Focus Mode</span>
            </button>

            <button
              type="button"
              onClick={() => {
                if (focusMode) {
                  setFocusMode(false);
                  setRightCollapsed(false);
                } else {
                  setRightCollapsed((v) => !v);
                }
              }}
              aria-label={showRightRail ? 'Collapse trace inspector' : 'Expand trace inspector'}
              title={showRightRail ? 'Collapse trace inspector' : 'Show trace inspector'}
              className="hidden cursor-pointer items-center gap-1.5 rounded-md px-2 py-1 text-[11px] font-medium text-zinc-600 transition-colors hover:bg-zinc-200/60 hover:text-zinc-950 dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100 lg:inline-flex"
            >
              <span>Trace</span>
              {showRightRail ? (
                <PanelRightClose className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <PanelRightOpen className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-6">
          {errorMessage && (
            <div
              role="alert"
              className="mx-auto mb-5 flex max-w-3xl items-start gap-2.5 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-700 dark:text-rose-300"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" aria-hidden="true" />
              <div className="flex-1">{errorMessage}</div>
              <button
                type="button"
                onClick={() => setErrorMessage(null)}
                className="cursor-pointer font-mono text-[11px] underline"
              >
                Dismiss
              </button>
            </div>
          )}

          {/* Live Streaming Execution View */}
          {isRunning ? (
            <div className="mx-auto max-w-3xl space-y-4">
              <div className="glass-panel rounded-xl px-5 py-4">
                <div className="font-mono text-[11px] text-amber-600 dark:text-amber-400">
                  Executing Query
                </div>
                <div className="font-display mt-1 text-base font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                  {liveQuery}
                </div>
              </div>

              <ExecutionPipelineStrip
                stages={livePipelineNodes}
                subtitle={`${liveChunks.length} candidate chunks inspected`}
                rightAction={
                  <button
                    type="button"
                    onClick={handleStopQuery}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-600 transition-colors hover:bg-rose-500/20 dark:text-rose-300"
                  >
                    <Square className="h-3 w-3" aria-hidden="true" />
                    Abort
                  </button>
                }
              />

              <div className="glass-panel rounded-xl p-6">
                {liveAnswer ? (
                  <CitationMarkdown
                    content={liveAnswer}
                    chunks={liveChunks}
                    activeCitationIndex={activeCitation}
                    onCitationHover={setHighlightedCitation}
                    onCitationClick={scrollToCitationChunk}
                  />
                ) : (
                  <div className="flex items-center gap-2.5 font-mono text-xs text-zinc-500 dark:text-zinc-400">
                    <span className="h-2 w-2 rounded-full bg-amber-500 animate-pulse" aria-hidden="true" />
                    Awaiting first grounded token…
                  </div>
                )}
              </div>
            </div>
          ) : activeTrace ? (
            /* Selected Trace Grounded Output */
            <div className={`mx-auto space-y-4 ${focusMode ? 'max-w-4xl' : 'max-w-3xl'}`}>
              <div className="flex items-start justify-between gap-4 pb-1">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
                    <span>{activeTrace.id}</span>
                    <span aria-hidden="true">·</span>
                    <span>{activeTrace.strategy.retrievalMode.toUpperCase()}</span>
                    <span aria-hidden="true">·</span>
                    <span>{activeTrace.strategy.chunkingStrategy}</span>
                    <span aria-hidden="true">·</span>
                    <span>Top-{activeTrace.strategy.topK}</span>
                    {activeTrace.routedModel && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-zinc-800 dark:text-zinc-200">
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
                  <h2 className="font-display mt-1.5 text-lg font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                    {activeTrace.query}
                  </h2>
                </div>
                <CopyButton
                  text={buildTraceMarkdown(activeTrace)}
                  label="Copy Answer"
                  copiedLabel="Copied"
                />
              </div>

              {completedTraceNodes && <ExecutionPipelineStrip stages={completedTraceNodes} />}

              {activeTrace.abstained && (
                <div
                  role="status"
                  className="flex items-start gap-3 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3.5 text-xs"
                >
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-rose-500"
                    aria-hidden="true"
                  />
                  <div>
                    <div className="font-semibold text-rose-700 dark:text-rose-300">
                      Deterministic Abstention Triggered
                    </div>
                    <p className="mt-0.5 text-rose-800/90 dark:text-rose-200/80">
                      {activeTrace.abstentionReason}
                    </p>
                  </div>
                </div>
              )}

              <div className="glass-panel rounded-xl p-6">
                <CitationMarkdown
                  content={activeTrace.answer}
                  chunks={activeTrace.retrievedChunks}
                  activeCitationIndex={activeCitation}
                  onCitationHover={setHighlightedCitation}
                  onCitationClick={scrollToCitationChunk}
                />

                {activeTrace.citedChunkIndices.length > 0 && (
                  <div className="mt-5 flex flex-wrap items-center gap-2 border-t border-[#E6E4DD] pt-3.5 text-xs text-zinc-500 dark:border-white/[0.08]">
                    <span>Cited sources:</span>
                    {activeTrace.citedChunkIndices.map((idx) => {
                      const chunk = activeTraceChunkMap.get(idx);
                      return (
                        <button
                          key={idx}
                          type="button"
                          onMouseEnter={() => setHighlightedCitation(idx)}
                          onMouseLeave={() => setHighlightedCitation(null)}
                          onClick={() => scrollToCitationChunk(idx)}
                          className="cursor-pointer rounded-md border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 font-mono text-[11px] font-medium text-amber-700 transition-colors hover:border-amber-500 hover:bg-amber-500/20 dark:text-amber-300"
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
            /* Smart Actionable Empty State */
            <div className="flex h-full flex-col items-center justify-center">
              <div className="w-full max-w-2xl space-y-6">
                <div className="text-center">
                  <h2 className="font-display text-xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                    {documents.length === 0
                      ? 'Start with a Document or Model Route'
                      : 'Ready for Grounded Retrieval'}
                  </h2>
                  <p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                    {documents.length === 0
                      ? 'Index any PDF, Markdown, DOCX, CSV, or JSON document to run hybrid dense + BM25 search with live latency and citation inspection.'
                      : 'Ask a question below or launch a quick diagnostic query against your indexed documents. Press / anywhere to focus the composer.'}
                  </p>
                </div>

                {documents.length === 0 ? (
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <button
                      type="button"
                      onClick={onNavigateToCorpus}
                      className="glass-panel group flex cursor-pointer flex-col items-start rounded-xl p-5 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-amber-500/45"
                    >
                      <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-amber-500/30 bg-amber-500/12 text-amber-600 dark:text-amber-400">
                        <FileUp className="h-4 w-4" aria-hidden="true" />
                      </div>
                      <div className="mt-4 flex w-full items-center justify-between gap-2">
                        <span className="font-display text-sm font-semibold text-zinc-950 dark:text-zinc-50">
                          Upload a Document
                        </span>
                        <ArrowUpRight className="h-4 w-4 text-zinc-400 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-amber-500" aria-hidden="true" />
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                        Ingest PDF, Markdown, DOCX, HTML, CSV, or JSON with SHA-256 deduplication and semantic chunking.
                      </p>
                    </button>

                    <button
                      type="button"
                      onClick={onNavigateToRouter}
                      className="glass-panel group flex cursor-pointer flex-col items-start rounded-xl p-5 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-amber-500/45"
                    >
                      <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-sky-500/30 bg-sky-500/12 text-sky-600 dark:text-sky-400">
                        <Waypoints className="h-4 w-4" aria-hidden="true" />
                      </div>
                      <div className="mt-4 flex w-full items-center justify-between gap-2">
                        <span className="font-display text-sm font-semibold text-zinc-950 dark:text-zinc-50">
                          Configure Model Router
                        </span>
                        <ArrowUpRight className="h-4 w-4 text-zinc-400 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-amber-500" aria-hidden="true" />
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                        Connect FreeLLMAPI, LiteLLM, OpenRouter, or Gemini Native with split role routing and live model discovery.
                      </p>
                    </button>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    {diagnosticPrompts.map((item) => (
                      <button
                        key={item.label}
                        type="button"
                        onClick={() => {
                          setQueryInput(item.query);
                          void executeQueryText(item.query);
                        }}
                        className="glass-panel group flex cursor-pointer flex-col items-start rounded-xl p-4 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-amber-500/45"
                      >
                        <span className="font-mono text-[11px] font-semibold text-amber-600 dark:text-amber-400">
                          {item.label}
                        </span>
                        <p className="mt-2 line-clamp-3 text-xs leading-relaxed text-zinc-700 dark:text-zinc-300">
                          {item.query}
                        </p>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Bottom Query Composer */}
        <form
          onSubmit={handleRunQuery}
          className="glass-rail border-t border-[#E6E4DD] p-4 dark:border-white/[0.08]"
        >
          <div className={`mx-auto flex items-end gap-2.5 ${focusMode ? 'max-w-4xl' : 'max-w-3xl'}`}>
            <div className="relative flex-1">
              <label htmlFor="rag-query-input" className="sr-only">
                Ask a grounded question over selected documents
              </label>
              <textarea
                ref={queryInputRef}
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
                    : 'Ask a grounded question across active documents (Enter to run)…'
                }
                className="w-full resize-none rounded-xl border border-[#E6E4DD] bg-white px-3.5 py-2.5 pr-12 text-sm text-zinc-950 placeholder:text-zinc-400 transition-colors focus:border-amber-500 focus:outline-none dark:border-white/[0.1] dark:bg-black/50 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-amber-500/60"
              />
              {!queryInput && (
                <kbd
                  aria-hidden="true"
                  className="pointer-events-none absolute top-2.5 right-3 rounded border border-[#E6E4DD] bg-[#F7F6F2] px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 dark:border-white/[0.08] dark:bg-white/[0.05] dark:text-zinc-500"
                >
                  /
                </kbd>
              )}
            </div>
            {isRunning ? (
              <button
                type="button"
                onClick={handleStopQuery}
                className="inline-flex h-11 shrink-0 cursor-pointer items-center gap-1.5 rounded-xl border border-rose-500/50 bg-rose-500/12 px-4 text-xs font-semibold whitespace-nowrap text-rose-600 transition-colors hover:bg-rose-500/20 dark:text-rose-300"
              >
                <Square className="h-3.5 w-3.5" aria-hidden="true" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={documents.length === 0}
                className="inline-flex h-11 shrink-0 cursor-pointer items-center gap-1.5 rounded-xl bg-amber-500 px-4 text-xs font-semibold whitespace-nowrap text-zinc-950 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.28)] transition-all hover:bg-amber-400 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                Run Query
              </button>
            )}
          </div>
        </form>
      </section>

      {/* RIGHT PANE: Real-Time Observability Trace Inspector */}
      {showRightRail && (
        <aside className="glass-rail flex min-h-0 flex-col border-t border-[#E6E4DD] dark:border-white/[0.08] lg:border-t-0 lg:border-l">
          <div className="flex items-center justify-between border-b border-[#E6E4DD] px-5 py-3 dark:border-white/[0.08]">
            <div>
              <h2 className="text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                Observability Trace
              </h2>
              {activeTrace && !isRunning && (
                <div className="mt-0.5 font-mono text-[10px] tabular-nums text-zinc-500 dark:text-zinc-400">
                  Top Score {activeTrace.topConfidenceScore.toFixed(3)} · {activeTrace.latencies.totalMs}ms
                </div>
              )}
            </div>
            {activeTrace && !isRunning && (
              <CopyButton
                text={JSON.stringify(activeTrace, null, 2)}
                label="Trace JSON"
                copiedLabel="Copied"
                size="xs"
              />
            )}
          </div>

          <div className="flex-1 space-y-5 overflow-y-auto p-5">
            {/* Proportional Stage Latency Waterfall */}
            <section aria-labelledby="latency-waterfall-heading">
              <div className="mb-2 flex items-center justify-between">
                <h3
                  id="latency-waterfall-heading"
                  className="text-xs font-medium text-zinc-600 dark:text-zinc-400"
                >
                  Latency Waterfall
                </h3>
                {latencies && (
                  <span className="font-mono text-[11px] font-semibold tabular-nums text-zinc-900 dark:text-zinc-100">
                    {latencies.totalMs}ms
                  </span>
                )}
              </div>
              <ProportionalWaterfallBar latencies={latencies} />
            </section>

            {/* Token & Cost Breakdown */}
            {activeTrace && !isRunning && (
              <section aria-label="Token usage breakdown">
                <div className="inset-well grid grid-cols-4 divide-x divide-[#E6E4DD] rounded-xl dark:divide-white/[0.07]">
                  {[
                    { label: 'Embed', val: activeTrace.usage.embeddingTokens.toLocaleString() },
                    { label: 'Prompt', val: activeTrace.usage.promptTokens.toLocaleString() },
                    { label: 'Output', val: activeTrace.usage.completionTokens.toLocaleString() },
                    { label: 'Est. USD', val: `$${activeTrace.usage.estimatedCostUsd.toFixed(5)}` },
                  ].map((stat) => (
                    <div key={stat.label} className="p-2.5">
                      <div className="text-[10px] text-zinc-500">{stat.label}</div>
                      <div className="mt-0.5 truncate font-mono text-[11px] font-semibold tabular-nums text-zinc-900 dark:text-zinc-100">
                        {stat.val}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* Ranked Retrieved Chunks with Mini Segmented Score Meters */}
            <section aria-labelledby="retrieved-chunks-heading">
              <div className="mb-2.5 flex items-center justify-between">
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
                <div className="inset-well rounded-xl p-4 text-xs leading-relaxed text-zinc-500 dark:text-zinc-400">
                  Run a query to inspect ranked passages, segmented Cosine / BM25 / RRF / Rerank score meters, and cross-encoder rationales.
                </div>
              ) : (
                <div className="space-y-3">
                  {displayedChunks.map((chunk) => {
                    const isHighlighted = activeCitation === chunk.citationIndex;
                    const isPulsing = pulsingCitation === chunk.citationIndex;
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
                        className={`cursor-pointer rounded-xl border p-3.5 transition-all duration-150 ${
                          isPulsing
                            ? 'animate-amber-pulse border-amber-500'
                            : isHighlighted
                              ? 'border-amber-500/70 bg-amber-500/[0.07] dark:border-amber-400/60 dark:bg-amber-500/[0.08]'
                              : 'border-[#E6E4DD] bg-white hover:border-zinc-300 dark:border-white/[0.08] dark:bg-white/[0.03] dark:hover:border-white/[0.15]'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5 font-mono text-[11px]">
                              <span className="rounded border border-amber-500/40 bg-amber-500/12 px-1.5 py-0 font-semibold text-amber-700 dark:text-amber-300">
                                [{chunk.citationIndex}]
                              </span>
                              <span className="truncate text-zinc-700 dark:text-zinc-300">
                                {chunk.chunkId}
                              </span>
                              <span className="text-zinc-400" aria-hidden="true">·</span>
                              <span className="tabular-nums text-zinc-500">p.{chunk.pageNumber}</span>
                            </div>
                            {chunk.sectionHeader && (
                              <div className="mt-1 truncate text-[11px] font-medium text-zinc-600 dark:text-zinc-400">
                                {chunk.sectionHeader}
                              </div>
                            )}
                          </div>
                          <RelevancePill
                            score={chunk.effectiveScore}
                            threshold={strategy.abstentionThreshold}
                          />
                        </div>

                        {/* Mini Segmented Score Breakdown Meters */}
                        <ScoreBreakdownMeters
                          chunk={chunk}
                          abstentionThreshold={strategy.abstentionThreshold}
                        />

                        {chunk.rerankRationale && (
                          <div className="mt-2.5 text-[11px] leading-relaxed text-zinc-600 dark:text-zinc-400">
                            <span className="font-medium text-zinc-800 dark:text-zinc-200">
                              Rerank:{' '}
                            </span>
                            {chunk.rerankRationale}
                          </div>
                        )}

                        <p
                          className={`mt-2 whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-zinc-700 dark:text-zinc-300 ${
                            isExpanded ? '' : 'line-clamp-4'
                          }`}
                        >
                          {chunk.content}
                        </p>
                        {chunk.content.length > 240 && (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              toggleChunkExpand(chunk.chunkId);
                            }}
                            className="mt-1.5 cursor-pointer font-mono text-[10px] font-medium text-amber-600 hover:text-amber-500 dark:text-amber-400"
                          >
                            {isExpanded ? 'Collapse excerpt' : 'Expand full chunk'}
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
      )}
    </div>
  );
}
