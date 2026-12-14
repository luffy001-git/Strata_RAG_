import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Database,
  FileUp,
  FlaskConical,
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
import { LatencyDonutWaterfall } from '../telemetry/LatencyDonutWaterfall';
import { MultiSignalBarChart } from '../telemetry/MultiSignalBarChart';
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
  onNavigateToEval: () => void;
  onNavigateToDatabase: () => void;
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
  onNavigateToEval,
  onNavigateToDatabase,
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
      {
        key: 'retrieving',
        label:
          strategy.retrievalMode === 'hybrid'
            ? 'Hybrid'
            : strategy.retrievalMode === 'bm25'
              ? 'BM25'
              : 'Dense',
      },
      { key: 'reranking', label: 'Rerank' },
      { key: 'generating', label: 'Stream' },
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
            ? 'Hybrid'
            : activeTrace.strategy.retrievalMode === 'bm25'
              ? 'BM25'
              : 'Dense',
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
        label: activeTrace.abstained ? 'Abstained' : 'Stream',
        status: activeTrace.abstained ? 'error' : 'done',
        latencyMs: activeTrace.latencies.ttftMs,
      },
    ];
  }, [activeTrace]);

  const diagnosticPrompts = useMemo(() => {
    const firstDoc = documents.find((d) => selectedDocSet.has(d.id)) ?? documents[0];
    if (!firstDoc) return [];
    const title = firstDoc.title.length > 38 ? `${firstDoc.title.slice(0, 38)}…` : firstDoc.title;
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

  // Strict balanced 3-pane workbench: 280px Left Config | 1fr Center Q&A | 380px Right Trace Inspector
  const gridColsClass =
    showLeftRail && showRightRail
      ? 'lg:grid-cols-[280px_minmax(0,1fr)_380px]'
      : showLeftRail && !showRightRail
        ? 'lg:grid-cols-[280px_minmax(0,1fr)]'
        : !showLeftRail && showRightRail
          ? 'lg:grid-cols-[minmax(0,1fr)_380px]'
          : 'lg:grid-cols-1';

  const quickActionCards = [
    {
      title: 'Upload PDF / Markdown',
      description:
        'Ingest PDF, Markdown, DOCX, HTML, CSV, or JSON with SHA-256 deduplication and semantic chunking.',
      icon: FileUp,
      iconTone: 'border-[#C7D2FE] bg-[#EEF2FF] text-[#6366F1] dark:border-indigo-400/35 dark:bg-indigo-500/15 dark:text-indigo-300',
      hoverBorder: 'hover:border-[#C7D2FE] dark:hover:border-indigo-400/50',
      onClick: onNavigateToCorpus,
    },
    {
      title: 'Configure FreeLLMAPI Router',
      description:
        'Connect FreeLLMAPI, LiteLLM, OpenRouter, or Gemini Native with split role routing and live model discovery.',
      icon: Waypoints,
      iconTone: 'border-[#BAE6FD] bg-[#F0F9FF] text-[#0EA5E9] dark:border-sky-400/35 dark:bg-sky-500/15 dark:text-sky-300',
      hoverBorder: 'hover:border-[#BAE6FD] dark:hover:border-sky-400/50',
      onClick: onNavigateToRouter,
    },
    {
      title: 'Load Sample Eval Suite',
      description:
        'Run automated A/B benchmarks measuring Hit Rate@K, MRR, Groundedness, Abstention, and P95 latency.',
      icon: FlaskConical,
      iconTone: 'border-[#A7F3D0] bg-[#ECFDF5] text-[#10B981] dark:border-emerald-400/35 dark:bg-emerald-500/15 dark:text-emerald-300',
      hoverBorder: 'hover:border-[#A7F3D0] dark:hover:border-emerald-400/50',
      onClick: onNavigateToEval,
    },
    {
      title: 'Inspect SQL Schema',
      description:
        'Review Supabase pgvector migrations, vector dimension locks, HNSW indexing, and IndexedDB fallback status.',
      icon: Database,
      iconTone: 'border-[#FED7AA] bg-[#FFF7ED] text-[#F97316] dark:border-orange-400/35 dark:bg-orange-500/15 dark:text-orange-300',
      hoverBorder: 'hover:border-[#FED7AA] dark:hover:border-orange-400/50',
      onClick: onNavigateToDatabase,
    },
  ];

  return (
    <div className={`grid h-full min-h-0 grid-cols-1 ${gridColsClass}`}>
      {/* LEFT PANE (280px): Active Corpus & Runtime RAG Controls */}
      {showLeftRail && (
        <aside className="studio-rail flex min-h-0 flex-col border-b border-[#E7E5E4] dark:border-white/[0.08] lg:border-r lg:border-b-0">
          {/* Unbroken h-14 Column Header */}
          <div className="flex h-14 shrink-0 items-center justify-between border-b border-[#E7E5E4] px-4 dark:border-white/[0.08]">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#6366F1]" aria-hidden="true" />
              <h2 className="font-display text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-100">
                Retrieval Config
              </h2>
            </div>
            <span className="font-mono text-[11px] tabular-nums text-[#57534E] dark:text-zinc-400">
              {selectedDocIds.length}/{documents.length} docs
            </span>
          </div>

          <div className="flex-1 space-y-5 overflow-y-auto p-4">
            {/* Active Documents */}
            <section aria-labelledby="active-docs-heading">
              <div className="mb-2 flex items-center justify-between">
                <h3
                  id="active-docs-heading"
                  className="text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-200"
                >
                  Active Documents
                </h3>
                <span className="font-mono text-[11px] tabular-nums text-[#78716C] dark:text-zinc-500">
                  {selectedDocIds.length}/{documents.length}
                </span>
              </div>

              {documents.length === 0 ? (
                <div className="studio-well rounded-xl p-3.5">
                  <p className="text-xs text-[#57534E] dark:text-zinc-400">
                    No indexed documents in corpus yet.
                  </p>
                  <button
                    type="button"
                    onClick={onNavigateToCorpus}
                    className="mt-2.5 inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#C7D2FE] bg-[#EEF2FF] px-3 text-xs font-medium text-[#4338CA] transition-colors hover:border-[#6366F1] dark:border-indigo-400/35 dark:bg-indigo-500/15 dark:text-indigo-200"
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
                            ? 'border-[#C7D2FE] bg-[#EEF2FF]/55 dark:border-indigo-400/35 dark:bg-indigo-500/12'
                            : 'border-transparent hover:bg-[#F4F2ED] dark:hover:bg-white/[0.03]'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleDocSelection(doc.id)}
                          className="mt-0.5 h-3.5 w-3.5 rounded accent-[#6366F1]"
                        />
                        <div className="min-w-0 flex-1">
                          <div className="truncate font-medium text-[#1C1917] dark:text-zinc-100">
                            {doc.title}
                          </div>
                          <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-[#57534E] dark:text-zinc-400">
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

            <hr className="border-[#E7E5E4] dark:border-white/[0.07]" />

            {/* Runtime RAG Pipeline Controls */}
            <section aria-labelledby="rag-controls-heading" className="space-y-4">
              <h3
                id="rag-controls-heading"
                className="text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-200"
              >
                Pipeline Parameters
              </h3>

              {/* Retrieval Mode Segmented Control (equal-width grid-cols-3 in #F4F2ED with crisp white active pill) */}
              <div>
                <span className="mb-1.5 block text-[11px] font-medium text-[#57534E] dark:text-zinc-400">
                  Retrieval Mode
                </span>
                <div
                  role="group"
                  aria-label="Retrieval Mode"
                  className="grid grid-cols-3 gap-1 rounded-lg border border-[#E7E5E4] bg-[#F4F2ED] p-1 dark:border-white/[0.08] dark:bg-white/[0.04]"
                >
                  {RETRIEVAL_MODES.map((m) => {
                    const active = strategy.retrievalMode === m.value;
                    return (
                      <button
                        key={m.value}
                        type="button"
                        onClick={() => onStrategyChange({ ...strategy, retrievalMode: m.value })}
                        className={`h-7 cursor-pointer rounded-md px-1.5 text-[11px] font-medium whitespace-nowrap transition-all duration-150 ${
                          active
                            ? 'border border-[#E7E5E4] bg-white text-[#1C1917] shadow-[0_1px_2px_rgba(28,25,23,0.06)] dark:border-white/[0.12] dark:bg-[#22222B] dark:text-zinc-50'
                            : 'border border-transparent text-[#57534E] hover:text-[#1C1917] dark:text-zinc-400 dark:hover:text-zinc-100'
                        }`}
                      >
                        {m.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Chunking Strategy Segmented Control */}
              <div>
                <span className="mb-1.5 block text-[11px] font-medium text-[#57534E] dark:text-zinc-400">
                  Chunking Strategy
                </span>
                <div
                  role="group"
                  aria-label="Chunking Strategy"
                  className="grid grid-cols-2 gap-1 rounded-lg border border-[#E7E5E4] bg-[#F4F2ED] p-1 dark:border-white/[0.08] dark:bg-white/[0.04]"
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
                        className={`h-7 cursor-pointer rounded-md px-2 text-[11px] font-medium whitespace-nowrap transition-all duration-150 ${
                          active
                            ? 'border border-[#E7E5E4] bg-white text-[#1C1917] shadow-[0_1px_2px_rgba(28,25,23,0.06)] dark:border-white/[0.12] dark:bg-[#22222B] dark:text-zinc-50'
                            : 'border border-transparent text-[#57534E] hover:text-[#1C1917] dark:text-zinc-400 dark:hover:text-zinc-100'
                        }`}
                      >
                        {mode === 'semantic' ? 'Semantic' : 'Fixed Size'}
                      </button>
                    );
                  })}
                </div>
                {mismatchedChunkingDocs.length > 0 && (
                  <div className="mt-2 rounded-lg border border-[#FED7AA] bg-[#FFF7ED] p-2.5 text-[11px] dark:border-orange-400/35 dark:bg-orange-500/12">
                    <div className="text-[#9A3412] dark:text-orange-200">
                      {mismatchedChunkingDocs.length} active doc
                      {mismatchedChunkingDocs.length > 1 ? 's' : ''} indexed under{' '}
                      <span className="font-mono font-semibold">{mismatchedChunkingDocs[0].chunkingStrategy}</span>.
                    </div>
                    <button
                      type="button"
                      disabled={isReindexing || isRunning}
                      onClick={() => void handleSyncChunkingStrategy()}
                      className="mt-2 inline-flex h-8 w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#FED7AA] bg-white px-3 font-mono text-[11px] font-medium text-[#C2410C] transition-colors hover:bg-[#FFEDD5] disabled:opacity-50 dark:border-orange-400/30 dark:bg-black/30 dark:text-orange-300"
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
                  <label htmlFor="topk-slider" className="text-[#57534E] dark:text-zinc-400">
                    Top-K Context Chunks
                  </label>
                  <span className="font-mono text-xs font-semibold tabular-nums text-[#4338CA] dark:text-indigo-300">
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
                  <label htmlFor="abstention-slider" className="text-[#57534E] dark:text-zinc-400">
                    Abstention Threshold
                  </label>
                  <span className="font-mono text-xs font-semibold tabular-nums text-[#4338CA] dark:text-indigo-300">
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
              <div className="studio-well flex items-center justify-between rounded-xl px-3.5 py-2.5">
                <div>
                  <div className="text-xs font-medium text-[#1C1917] dark:text-zinc-100">
                    Cross-Encoder Reranker
                  </div>
                  <div className="text-[11px] text-[#57534E] dark:text-zinc-400">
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
                      ? 'border-[#6366F1] bg-[#6366F1]'
                      : 'border-[#D6D3D1] bg-[#E7E5E4] dark:border-white/[0.12] dark:bg-white/[0.08]'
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

            <hr className="border-[#E7E5E4] dark:border-white/[0.07]" />

            {/* Persisted Query Traces History */}
            <section aria-labelledby="trace-history-heading">
              <div className="mb-2 flex items-center justify-between">
                <h3
                  id="trace-history-heading"
                  className="text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-200"
                >
                  Trace History
                </h3>
                <span className="font-mono text-[11px] tabular-nums text-[#78716C] dark:text-zinc-500">
                  {traces.length}
                </span>
              </div>

              {traces.length === 0 ? (
                <p className="text-xs text-[#57534E] dark:text-zinc-400">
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
                            ? 'border-[#C7D2FE] bg-[#EEF2FF]/65 dark:border-indigo-400/35 dark:bg-indigo-500/12'
                            : 'border-transparent hover:bg-[#F4F2ED] dark:hover:bg-white/[0.03]'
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
                          <div className="truncate font-medium text-[#1C1917] dark:text-zinc-100">
                            {tr.query}
                          </div>
                          <div className="mt-1 flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-[#57534E] dark:text-zinc-400">
                            <span>{tr.strategy.retrievalMode}</span>
                            <span aria-hidden="true">·</span>
                            <span>{tr.latencies.totalMs}ms</span>
                            <span aria-hidden="true">·</span>
                            <span
                              className={
                                tr.abstained
                                  ? 'font-semibold text-[#BE123C] dark:text-rose-400'
                                  : 'font-semibold text-[#047857] dark:text-emerald-400'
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
                          className="cursor-pointer rounded-md p-1 text-[#78716C] opacity-0 transition-opacity hover:bg-[#FFF1F2] hover:text-[#F43F5E] group-hover:opacity-100 focus:opacity-100"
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

      {/* CENTER PANE (1fr): Streaming Grounded Q&A */}
      <section className="flex min-h-0 flex-col bg-[#FAF9F6] dark:bg-[#0E0E12]">
        {/* Unbroken h-14 Column Header */}
        <div className="studio-rail flex h-14 shrink-0 items-center justify-between border-b border-[#E7E5E4] px-4 dark:border-white/[0.08]">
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
              className="hidden h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#E7E5E4] bg-white px-3 text-xs font-medium whitespace-nowrap text-[#57534E] transition-colors hover:border-[#C7D2FE] hover:bg-[#EEF2FF]/60 hover:text-[#4338CA] dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-indigo-400/40 lg:inline-flex"
            >
              {showLeftRail ? (
                <PanelLeftClose className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <PanelLeftOpen className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>Controls</span>
            </button>

            <span className="hidden font-mono text-[11px] tabular-nums text-[#57534E] dark:text-zinc-400 sm:inline">
              {strategy.retrievalMode.toUpperCase()} · K={strategy.topK} ·{' '}
              {strategy.useReranker ? 'Reranker On' : 'Reranker Off'}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setFocusMode((v) => !v)}
              aria-pressed={focusMode}
              className={`inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg border px-3 text-xs font-medium whitespace-nowrap transition-all duration-150 ${
                focusMode
                  ? 'border-[#C7D2FE] bg-[#EEF2FF] text-[#4338CA] dark:border-indigo-400/40 dark:bg-indigo-500/15 dark:text-indigo-200'
                  : 'border-[#E7E5E4] bg-white text-[#57534E] hover:border-[#C7D2FE] hover:bg-[#EEF2FF]/60 hover:text-[#4338CA] dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300'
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
              className="hidden h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#E7E5E4] bg-white px-3 text-xs font-medium whitespace-nowrap text-[#57534E] transition-colors hover:border-[#C7D2FE] hover:bg-[#EEF2FF]/60 hover:text-[#4338CA] dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-indigo-400/40 lg:inline-flex"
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
              className="mx-auto mb-5 flex max-w-3xl items-start gap-2.5 rounded-xl border border-[#FECDD3] bg-[#FFF1F2] px-4 py-3 text-xs text-[#BE123C] dark:border-rose-500/35 dark:bg-rose-500/12 dark:text-rose-300"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#F43F5E]" aria-hidden="true" />
              <div className="flex-1">{errorMessage}</div>
              <button
                type="button"
                onClick={() => setErrorMessage(null)}
                className="cursor-pointer font-mono text-[11px] font-medium underline"
              >
                Dismiss
              </button>
            </div>
          )}

          {/* Live Streaming Execution View */}
          {isRunning ? (
            <div className="mx-auto max-w-3xl space-y-4">
              <div className="studio-card rounded-xl px-5 py-4">
                <div className="font-mono text-[11px] font-medium text-[#4338CA] dark:text-indigo-300">
                  Executing Query
                </div>
                <div className="font-display mt-1 text-base font-semibold tracking-tight text-[#1C1917] dark:text-zinc-50">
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
                    className="inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#FECDD3] bg-[#FFF1F2] px-3 text-xs font-medium text-[#BE123C] transition-colors hover:border-[#F43F5E] dark:border-rose-500/40 dark:bg-rose-500/15 dark:text-rose-300"
                  >
                    <Square className="h-3 w-3" aria-hidden="true" />
                    Abort
                  </button>
                }
              />

              <div className="studio-card rounded-xl p-6">
                {liveAnswer ? (
                  <CitationMarkdown
                    content={liveAnswer}
                    chunks={liveChunks}
                    activeCitationIndex={activeCitation}
                    onCitationHover={setHighlightedCitation}
                    onCitationClick={scrollToCitationChunk}
                  />
                ) : (
                  <div className="flex items-center gap-2.5 font-mono text-xs text-[#57534E] dark:text-zinc-400">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-[#6366F1]" aria-hidden="true" />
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
                  <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] tabular-nums text-[#57534E] dark:text-zinc-400">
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
                        <span className="font-medium text-[#1C1917] dark:text-zinc-200">
                          {activeTrace.routedModel}
                        </span>
                      </>
                    )}
                    {activeTrace.routedVia && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="font-medium text-[#047857] dark:text-emerald-400">
                          via {activeTrace.routedVia}
                        </span>
                      </>
                    )}
                    <span aria-hidden="true">·</span>
                    <span>{new Date(activeTrace.createdAt).toLocaleTimeString()}</span>
                  </div>
                  <h2 className="font-display mt-1.5 text-lg font-semibold tracking-tight text-[#1C1917] dark:text-zinc-50">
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
                  className="flex items-start gap-3 rounded-xl border border-[#FECDD3] bg-[#FFF1F2] px-4 py-3.5 text-xs dark:border-rose-500/35 dark:bg-rose-500/12"
                >
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-[#F43F5E]"
                    aria-hidden="true"
                  />
                  <div>
                    <div className="font-semibold text-[#BE123C] dark:text-rose-300">
                      Deterministic Abstention Triggered
                    </div>
                    <p className="mt-0.5 text-[#9F1239] dark:text-rose-200/80">
                      {activeTrace.abstentionReason}
                    </p>
                  </div>
                </div>
              )}

              <div className="studio-card rounded-xl p-6">
                <CitationMarkdown
                  content={activeTrace.answer}
                  chunks={activeTrace.retrievedChunks}
                  activeCitationIndex={activeCitation}
                  onCitationHover={setHighlightedCitation}
                  onCitationClick={scrollToCitationChunk}
                />

                {activeTrace.citedChunkIndices.length > 0 && (
                  <div className="mt-5 flex flex-wrap items-center gap-2 border-t border-[#E7E5E4] pt-3.5 text-xs text-[#57534E] dark:border-white/[0.08] dark:text-zinc-400">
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
                          className="cursor-pointer rounded-md border border-[#FED7AA] bg-[#FFF7ED] px-2 py-0.5 font-mono text-[11px] font-semibold text-[#C2410C] transition-colors hover:border-[#F97316] hover:bg-[#FFEDD5] dark:border-orange-400/35 dark:bg-orange-500/15 dark:text-orange-300"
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
            /* Centered Symmetric 2x2 Grid of Pastel Quick-Action Cards */
            <div className="flex h-full flex-col items-center justify-center">
              <div className="w-full max-w-2xl space-y-6">
                <div className="text-center">
                  <h2 className="font-display text-xl font-semibold tracking-tight text-[#1C1917] dark:text-zinc-50">
                    {documents.length === 0
                      ? 'Pastel Studio RAG Workbench'
                      : 'Ready for Grounded Retrieval'}
                  </h2>
                  <p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-[#57534E] dark:text-zinc-400">
                    {documents.length === 0
                      ? 'Index technical documents, connect a model router, benchmark retrieval strategies, or inspect pgvector schemas.'
                      : 'Ask a grounded question below or launch a quick diagnostic query. Press / anywhere to focus the composer.'}
                  </p>
                </div>

                {/* Symmetric 2x2 Quick-Action Grid */}
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  {quickActionCards.map((card) => {
                    const Icon = card.icon;
                    return (
                      <button
                        key={card.title}
                        type="button"
                        onClick={card.onClick}
                        className={`studio-card group flex cursor-pointer flex-col items-start rounded-xl p-5 text-left transition-all duration-150 hover:-translate-y-0.5 ${card.hoverBorder}`}
                      >
                        <div
                          className={`flex h-9 w-9 items-center justify-center rounded-lg border ${card.iconTone}`}
                        >
                          <Icon className="h-4 w-4" aria-hidden="true" />
                        </div>
                        <div className="mt-3.5 flex w-full items-center justify-between gap-2">
                          <span className="font-display text-sm font-semibold tracking-tight text-[#1C1917] dark:text-zinc-50">
                            {card.title}
                          </span>
                          <ArrowUpRight
                            className="h-4 w-4 shrink-0 text-[#78716C] transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[#6366F1]"
                            aria-hidden="true"
                          />
                        </div>
                        <p className="mt-1.5 text-xs leading-relaxed text-[#57534E] dark:text-zinc-400">
                          {card.description}
                        </p>
                      </button>
                    );
                  })}
                </div>

                {/* Quick diagnostic prompts when corpus already has indexed docs */}
                {documents.length > 0 && diagnosticPrompts.length > 0 && (
                  <div className="space-y-2.5 pt-1">
                    <div className="text-center font-mono text-[11px] text-[#57534E] dark:text-zinc-400">
                      Quick diagnostic queries for active corpus
                    </div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      {diagnosticPrompts.map((item) => (
                        <button
                          key={item.label}
                          type="button"
                          onClick={() => {
                            setQueryInput(item.query);
                            void executeQueryText(item.query);
                          }}
                          className="studio-card group flex cursor-pointer flex-col items-start rounded-xl p-3.5 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-[#C7D2FE]"
                        >
                          <span className="font-mono text-[11px] font-semibold text-[#4338CA] dark:text-indigo-300">
                            {item.label}
                          </span>
                          <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-[#57534E] dark:text-zinc-300">
                            {item.query}
                          </p>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Bottom Query Composer */}
        <form
          onSubmit={handleRunQuery}
          className="studio-rail border-t border-[#E7E5E4] px-5 py-4 dark:border-white/[0.08]"
        >
          <div className={`mx-auto flex items-end gap-3 ${focusMode ? 'max-w-4xl' : 'max-w-3xl'}`}>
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
                className="w-full resize-none rounded-xl border border-[#E7E5E4] bg-[#F4F2ED] px-3.5 py-2.5 pr-11 text-sm text-[#1C1917] placeholder:text-[#78716C] transition-colors focus:border-[#6366F1] focus:bg-white focus:outline-none dark:border-white/[0.1] dark:bg-black/40 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-indigo-400 dark:focus:bg-black/60"
              />
              {!queryInput && (
                <kbd
                  aria-hidden="true"
                  className="pointer-events-none absolute top-2.5 right-3 rounded-md border border-[#E7E5E4] bg-white px-1.5 py-0.5 font-mono text-[10px] text-[#78716C] dark:border-white/[0.08] dark:bg-white/[0.05] dark:text-zinc-500"
                >
                  /
                </kbd>
              )}
            </div>
            {isRunning ? (
              <button
                type="button"
                onClick={handleStopQuery}
                className="inline-flex h-9 shrink-0 cursor-pointer items-center justify-center gap-2 rounded-lg border border-[#FECDD3] bg-[#FFF1F2] px-3.5 text-xs font-medium whitespace-nowrap text-[#BE123C] transition-colors hover:border-[#F43F5E] dark:border-rose-500/40 dark:bg-rose-500/15 dark:text-rose-300"
              >
                <Square className="h-3.5 w-3.5" aria-hidden="true" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={documents.length === 0}
                className="inline-flex h-9 shrink-0 cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#6366F1] px-3.5 text-xs font-medium whitespace-nowrap text-white shadow-[0_1px_2px_rgba(99,102,241,0.28)] transition-all hover:bg-[#4F46E5] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-45"
              >
                <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                Run Query
              </button>
            )}
          </div>
        </form>
      </section>

      {/* RIGHT PANE (380px): Real-Time Observability Trace Inspector with Responsive SVG Telemetry */}
      {showRightRail && (
        <aside className="studio-rail flex min-h-0 flex-col border-t border-[#E7E5E4] dark:border-white/[0.08] lg:border-t-0 lg:border-l">
          {/* Unbroken h-14 Column Header */}
          <div className="flex h-14 shrink-0 items-center justify-between border-b border-[#E7E5E4] px-4 dark:border-white/[0.08]">
            <div className="min-w-0">
              <h2 className="font-display text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-100">
                Observability Trace
              </h2>
              {activeTrace && !isRunning && (
                <div className="mt-0.5 truncate font-mono text-[10px] tabular-nums text-[#57534E] dark:text-zinc-400">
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

          <div className="flex-1 space-y-5 overflow-y-auto p-4">
            {/* 1. Proportional Latency Donut & Stage Waterfall */}
            <section aria-labelledby="latency-waterfall-heading">
              <div className="mb-2 flex items-center justify-between">
                <h3
                  id="latency-waterfall-heading"
                  className="text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-200"
                >
                  Latency Donut &amp; Waterfall
                </h3>
                {latencies && (
                  <span className="font-mono text-[11px] font-semibold tabular-nums text-[#4338CA] dark:text-indigo-300">
                    {latencies.totalMs}ms
                  </span>
                )}
              </div>
              <LatencyDonutWaterfall latencies={latencies} />
            </section>

            {/* 2. Multi-Signal Retrieval Grouped SVG Bar Chart */}
            <section aria-labelledby="multi-signal-chart-heading">
              <div className="mb-2 flex items-center justify-between">
                <h3
                  id="multi-signal-chart-heading"
                  className="text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-200"
                >
                  Multi-Signal Retrieval Scores
                </h3>
                <span className="font-mono text-[11px] tabular-nums text-[#57534E] dark:text-zinc-400">
                  Top-{displayedChunks.length}
                </span>
              </div>
              <MultiSignalBarChart
                chunks={displayedChunks}
                activeCitationIndex={activeCitation}
                onChunkHover={setHighlightedCitation}
                onChunkClick={scrollToCitationChunk}
              />
            </section>

            {/* Token & Cost Breakdown */}
            {activeTrace && !isRunning && (
              <section aria-label="Token usage breakdown">
                <div className="studio-well grid grid-cols-4 divide-x divide-[#E7E5E4] rounded-xl dark:divide-white/[0.07]">
                  {[
                    { label: 'Embed', val: activeTrace.usage.embeddingTokens.toLocaleString() },
                    { label: 'Prompt', val: activeTrace.usage.promptTokens.toLocaleString() },
                    { label: 'Output', val: activeTrace.usage.completionTokens.toLocaleString() },
                    { label: 'Est. USD', val: `$${activeTrace.usage.estimatedCostUsd.toFixed(5)}` },
                  ].map((stat) => (
                    <div key={stat.label} className="p-2.5">
                      <div className="text-[10px] text-[#57534E] dark:text-zinc-400">{stat.label}</div>
                      <div className="mt-0.5 truncate font-mono text-[11px] font-semibold tabular-nums text-[#1C1917] dark:text-zinc-100">
                        {stat.val}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* 3. Ranked Retrieved Chunks */}
            <section aria-labelledby="retrieved-chunks-heading">
              <div className="mb-2.5 flex items-center justify-between">
                <h3
                  id="retrieved-chunks-heading"
                  className="text-xs font-semibold tracking-tight text-[#1C1917] dark:text-zinc-200"
                >
                  Ranked Retrieved Chunks
                </h3>
                <span className="font-mono text-[11px] tabular-nums text-[#57534E] dark:text-zinc-400">
                  {displayedChunks.length} chunks
                </span>
              </div>

              {displayedChunks.length === 0 ? (
                <div className="studio-well rounded-xl p-4 text-xs leading-relaxed text-[#57534E] dark:text-zinc-400">
                  Run a query to inspect ranked passages, Cosine / BM25 / RRF / Rerank score meters, and cross-encoder rationales.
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
                            ? 'animate-pastel-pulse border-[#F97316]'
                            : isHighlighted
                              ? 'border-[#FED7AA] bg-[#FFF7ED] dark:border-orange-400/50 dark:bg-orange-500/12'
                              : 'border-[#E7E5E4] bg-white shadow-[0_1px_3px_rgba(28,25,23,0.04)] hover:border-[#C7D2FE] dark:border-white/[0.08] dark:bg-white/[0.03] dark:hover:border-indigo-400/40'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5 font-mono text-[11px]">
                              <span className="rounded-md border border-[#FED7AA] bg-[#FFF7ED] px-1.5 py-0 font-semibold text-[#C2410C] dark:border-orange-400/35 dark:bg-orange-500/15 dark:text-orange-300">
                                [{chunk.citationIndex}]
                              </span>
                              <span className="truncate text-[#1C1917] dark:text-zinc-300">
                                {chunk.chunkId}
                              </span>
                              <span className="text-[#A8A29E]" aria-hidden="true">·</span>
                              <span className="tabular-nums text-[#57534E] dark:text-zinc-400">
                                p.{chunk.pageNumber}
                              </span>
                            </div>
                            {chunk.sectionHeader && (
                              <div className="mt-1 truncate text-[11px] font-medium text-[#57534E] dark:text-zinc-400">
                                {chunk.sectionHeader}
                              </div>
                            )}
                          </div>
                          <RelevancePill
                            score={chunk.effectiveScore}
                            threshold={strategy.abstentionThreshold}
                          />
                        </div>

                        {/* Segmented Score Breakdown Meters */}
                        <ScoreBreakdownMeters
                          chunk={chunk}
                          abstentionThreshold={strategy.abstentionThreshold}
                        />

                        {chunk.rerankRationale && (
                          <div className="mt-2.5 text-[11px] leading-relaxed text-[#57534E] dark:text-zinc-400">
                            <span className="font-semibold text-[#1C1917] dark:text-zinc-200">
                              Rerank:{' '}
                            </span>
                            {chunk.rerankRationale}
                          </div>
                        )}

                        <p
                          className={`mt-2 whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-[#1C1917]/90 dark:text-zinc-300 ${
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
                            className="mt-1.5 cursor-pointer font-mono text-[10px] font-medium text-[#4338CA] hover:text-[#6366F1] dark:text-indigo-300"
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
