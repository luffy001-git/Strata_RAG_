import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Download,
  FileCode,
  FileUp,
  Play,
  Square,
  Trash2,
} from 'lucide-react';
import { runEvaluationSuite } from '../../core/eval/harness';
import {
  generateReadmeBenchmarkMarkdown,
  parseEvalJsonl,
  serializeEvalJsonl,
} from '../../core/eval/jsonl';
import { generateId } from '../../core/ingestion/hash';
import {
  DEFAULT_STRATEGY_CONFIG,
  type ChunkingStrategy,
  type DbAdapterStatus,
  type Document,
  type EvalCase,
  type EvalDataset,
  type EvalResult,
  type EvalRun,
  type RetrievalMode,
  type StrategyConfig,
} from '../../domain/schemas';
import { routeGenerateDraftEvalDataset } from '../../infrastructure/llm/routerService';
import type { IRagRepository } from '../../infrastructure/db/repository';
import { BenchmarkComparisonChart } from '../telemetry/BenchmarkComparisonChart';
import { CopyButton } from '../telemetry/CopyButton';

interface EvalLabProps {
  repository: IRagRepository;
  documents: Document[];
  datasets: EvalDataset[];
  runs: EvalRun[];
  dbStatus: DbAdapterStatus;
  onEvalStateChanged: () => Promise<void>;
}

type FailureFilter = 'all' | 'retrieval_miss' | 'hallucinated_citation' | 'abstention_fail';

const STRATEGY_PRESETS: Array<{ id: string; label: string; config: StrategyConfig }> = [
  {
    id: 'preset_fixed_dense',
    label: 'Run A: Fixed 512 + Dense',
    config: {
      ...DEFAULT_STRATEGY_CONFIG,
      label: 'Fixed 512 + Dense',
      chunkingStrategy: 'fixed',
      chunkSize: 512,
      chunkOverlap: 64,
      retrievalMode: 'dense',
      topK: 5,
      useReranker: false,
      abstentionThreshold: 0.45,
    },
  },
  {
    id: 'preset_semantic_hybrid_rerank',
    label: 'Run B: Semantic + Hybrid RRF + Reranker',
    config: {
      ...DEFAULT_STRATEGY_CONFIG,
      label: 'Semantic + Hybrid RRF + Reranker',
      chunkingStrategy: 'semantic',
      chunkSize: 600,
      chunkOverlap: 100,
      retrievalMode: 'hybrid',
      topK: 5,
      useReranker: true,
      abstentionThreshold: 0.45,
    },
  },
  {
    id: 'preset_bm25_only',
    label: 'Baseline: Sparse BM25 Only',
    config: {
      ...DEFAULT_STRATEGY_CONFIG,
      label: 'Sparse BM25 Only',
      chunkingStrategy: 'semantic',
      chunkSize: 600,
      chunkOverlap: 100,
      retrievalMode: 'bm25',
      topK: 5,
      useReranker: false,
      abstentionThreshold: 0.45,
    },
  },
];

function formatPct(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

export function EvalLab({
  repository,
  documents,
  datasets,
  runs,
  dbStatus,
  onEvalStateChanged,
}: EvalLabProps) {
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);
  const [selectedDocId, setSelectedDocId] = useState<string>('');
  const [runName, setRunName] = useState('Run B: Semantic + Hybrid RRF + Reranker');
  const [strategy, setStrategy] = useState<StrategyConfig>(STRATEGY_PRESETS[1].config);

  const [isGeneratingDraft, setIsGeneratingDraft] = useState(false);
  const [isRunningEval, setIsRunningEval] = useState(false);
  const [activeRun, setActiveRun] = useState<EvalRun | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [runResults, setRunResults] = useState<EvalResult[]>([]);
  const [expandedRowId, setExpandedRowId] = useState<string | null>(null);

  const [compareRunAId, setCompareRunAId] = useState<string>('');
  const [compareRunBId, setCompareRunBId] = useState<string>('');
  const [failureFilter, setFailureFilter] = useState<FailureFilter>('all');

  const [showDatasetCases, setShowDatasetCases] = useState(false);
  const [showReadmeModal, setShowReadmeModal] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [evalStatusMessage, setEvalStatusMessage] = useState<string | null>(null);

  const jsonlInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!selectedDocId && documents.length > 0) {
      setSelectedDocId(documents[0].id);
    }
  }, [documents, selectedDocId]);

  useEffect(() => {
    if (!selectedDatasetId && datasets.length > 0) {
      setSelectedDatasetId(datasets[0].id);
    } else if (selectedDatasetId && !datasets.some((d) => d.id === selectedDatasetId)) {
      setSelectedDatasetId(datasets[0]?.id ?? null);
    }
  }, [datasets, selectedDatasetId]);

  useEffect(() => {
    if (!selectedRunId && runs.length > 0) {
      setSelectedRunId(runs[0].id);
    } else if (selectedRunId && !runs.some((r) => r.id === selectedRunId)) {
      setSelectedRunId(runs[0]?.id ?? null);
    }
    if (runs.length >= 2 && !compareRunAId && !compareRunBId) {
      setCompareRunAId(runs[1].id);
      setCompareRunBId(runs[0].id);
    }
  }, [runs, selectedRunId, compareRunAId, compareRunBId]);

  useEffect(() => {
    if (isRunningEval) return;
    let active = true;
    if (!selectedRunId) {
      setRunResults([]);
      return;
    }
    repository.listEvalResultsByRun(selectedRunId).then((res) => {
      if (active) setRunResults(res);
    });
    return () => {
      active = false;
    };
  }, [selectedRunId, isRunningEval, runs, repository]);

  const selectedDataset = useMemo(
    () => datasets.find((d) => d.id === selectedDatasetId) ?? null,
    [datasets, selectedDatasetId]
  );

  const displayedRun = isRunningEval
    ? activeRun
    : runs.find((r) => r.id === selectedRunId) ?? null;

  const filteredResults = useMemo(() => {
    switch (failureFilter) {
      case 'retrieval_miss':
        return runResults.filter((r) => !r.isUnanswerable && !r.hitAtK);
      case 'hallucinated_citation':
        return runResults.filter((r) => r.hasHallucinatedCitation);
      case 'abstention_fail':
        return runResults.filter((r) => !r.abstentionCorrect);
      default:
        return runResults;
    }
  }, [runResults, failureFilter]);

  const compareRunA = useMemo(
    () => runs.find((r) => r.id === compareRunAId) ?? null,
    [runs, compareRunAId]
  );
  const compareRunB = useMemo(
    () => runs.find((r) => r.id === compareRunBId) ?? null,
    [runs, compareRunBId]
  );

  const readmeMarkdown = useMemo(
    () => generateReadmeBenchmarkMarkdown(runs, dbStatus.label),
    [runs, dbStatus.label]
  );

  const handleGenerateDraft20 = async () => {
    const targetDoc = documents.find((d) => d.id === selectedDocId) ?? documents[0];
    if (!targetDoc) {
      setErrorBanner('Index at least one document in Corpus & Chunks before generating a 20-question draft dataset.');
      return;
    }

    setErrorBanner(null);
    setIsGeneratingDraft(true);

    try {
      const chunks = await repository.listChunksByDocument(targetDoc.id);
      const draftCases = await routeGenerateDraftEvalDataset({
        documentTitle: targetDoc.title,
        targetCount: 20,
        chunks: chunks.map((c) => ({
          pageNumber: c.pageNumber,
          sectionHeader: c.sectionHeader,
          content: c.content,
        })),
      });

      const dataset: EvalDataset = {
        id: generateId('ds'),
        name: `Draft 20-Case Benchmark — ${targetDoc.title.slice(0, 30)}`,
        documentId: targetDoc.id,
        cases: draftCases,
        createdAt: new Date().toISOString(),
      };

      await repository.saveEvalDataset(dataset);
      await onEvalStateChanged();
      setSelectedDatasetId(dataset.id);
      setShowDatasetCases(true);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Failed to generate draft dataset.');
    } finally {
      setIsGeneratingDraft(false);
    }
  };

  const handleImportJsonl = async (file: File) => {
    setErrorBanner(null);
    const text = await file.text();
    const parsed = parseEvalJsonl(text);

    if (parsed.errors.length > 0 && parsed.cases.length === 0) {
      setErrorBanner(
        `JSONL import failed on line ${parsed.errors[0].line}: ${parsed.errors[0].message}`
      );
      return;
    }

    if (parsed.errors.length > 0) {
      setErrorBanner(
        `Imported ${parsed.cases.length} valid cases; skipped ${parsed.errors.length} invalid lines (first error line ${parsed.errors[0].line}: ${parsed.errors[0].message}).`
      );
    }

    const dataset: EvalDataset = {
      id: generateId('ds'),
      name: file.name.replace(/\.jsonl$/i, ''),
      documentId: selectedDocId || null,
      cases: parsed.cases,
      createdAt: new Date().toISOString(),
    };

    await repository.saveEvalDataset(dataset);
    await onEvalStateChanged();
    setSelectedDatasetId(dataset.id);
  };

  const handleExportJsonl = () => {
    if (!selectedDataset) return;
    const content = serializeEvalJsonl(selectedDataset.cases);
    const blob = new Blob([content], { type: 'application/x-ndjson' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${selectedDataset.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.jsonl`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleRemoveCaseFromDataset = async (caseId: string) => {
    if (!selectedDataset) return;
    const updated: EvalDataset = {
      ...selectedDataset,
      cases: selectedDataset.cases.filter((c) => c.id !== caseId),
    };
    await repository.saveEvalDataset(updated);
    await onEvalStateChanged();
  };

  const handleStartEvaluation = async () => {
    if (!selectedDataset || selectedDataset.cases.length === 0) {
      setErrorBanner('Load or import an evaluation dataset first.');
      return;
    }
    if (documents.length === 0) {
      setErrorBanner('Index at least one document in Corpus & Chunks before running an evaluation.');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setErrorBanner(null);
    setEvalStatusMessage(null);
    setIsRunningEval(true);
    setRunResults([]);
    setFailureFilter('all');

    const targetDocs = selectedDocId ? [selectedDocId] : documents.map((d) => d.id);

    try {
      const { run } = await runEvaluationSuite({
        runName: runName.trim() || strategy.label,
        dataset: selectedDataset,
        documentIds: targetDocs,
        strategy,
        repository,
        onRunInitialized: (initialized) => {
          setActiveRun(initialized);
          setSelectedRunId(initialized.id);
        },
        onCaseResult: (result, updatedRun) => {
          setActiveRun(updatedRun);
          setRunResults((prev) => [...prev, result]);
        },
        onStatusMessage: (msg) => setEvalStatusMessage(msg),
        onCorpusReindexed: onEvalStateChanged,
        signal: controller.signal,
      });

      setActiveRun(run);
      setSelectedRunId(run.id);
      await onEvalStateChanged();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Evaluation suite failed.');
    } finally {
      setIsRunningEval(false);
      setEvalStatusMessage(null);
      abortRef.current = null;
    }
  };

  const handleStopEvaluation = () => {
    abortRef.current?.abort();
  };

  const handleDeleteRun = async (runId: string) => {
    await repository.deleteEvalRun(runId);
    await onEvalStateChanged();
  };

  const handleDownloadReadme = () => {
    const blob = new Blob([readmeMarkdown], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'RAG_BENCHMARK.md';
    a.click();
    URL.revokeObjectURL(url);
  };

  const fieldClass =
    'w-full rounded-lg border border-[#E6E4DD] bg-[#F7F6F2] px-2.5 py-1.5 text-xs text-zinc-900 focus:border-amber-500 focus:bg-white focus:outline-none dark:border-white/[0.1] dark:bg-black/40 dark:text-zinc-100';

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-7xl space-y-6">
        {errorBanner && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-700 dark:text-rose-300"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" aria-hidden="true" />
            <span className="flex-1">{errorBanner}</span>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              className="cursor-pointer font-mono text-[11px] underline"
            >
              Dismiss
            </button>
          </div>
        )}

        {evalStatusMessage && (
          <div
            role="status"
            className="flex items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 font-mono text-xs text-amber-800 dark:text-amber-300"
          >
            <span>{evalStatusMessage}</span>
          </div>
        )}

        {/* Top Row: Dataset Management & Benchmark Runner Config */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Dataset Manager */}
          <div className="glass-panel flex flex-col justify-between rounded-xl p-5">
            <div>
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                  Evaluation Dataset (JSONL)
                </h2>
                {selectedDataset && (
                  <span className="font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
                    {selectedDataset.cases.length} cases ·{' '}
                    {selectedDataset.cases.filter((c) => c.is_unanswerable).length} unanswerable
                  </span>
                )}
              </div>

              <div className="mt-3.5 grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="eval-dataset-select"
                    className="mb-1 block text-[11px] font-medium text-zinc-500 dark:text-zinc-400"
                  >
                    Active Dataset
                  </label>
                  <select
                    id="eval-dataset-select"
                    value={selectedDatasetId ?? ''}
                    onChange={(e) => setSelectedDatasetId(e.target.value || null)}
                    className={fieldClass}
                  >
                    {datasets.length === 0 ? (
                      <option value="">No datasets loaded</option>
                    ) : (
                      datasets.map((ds) => (
                        <option key={ds.id} value={ds.id}>
                          {ds.name} ({ds.cases.length})
                        </option>
                      ))
                    )}
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="eval-doc-scope"
                    className="mb-1 block text-[11px] font-medium text-zinc-500 dark:text-zinc-400"
                  >
                    Target Corpus Document
                  </label>
                  <select
                    id="eval-doc-scope"
                    value={selectedDocId}
                    onChange={(e) => setSelectedDocId(e.target.value)}
                    className={fieldClass}
                  >
                    <option value="">All Indexed Documents ({documents.length})</option>
                    {documents.map((doc) => (
                      <option key={doc.id} value={doc.id}>
                        {doc.title}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>

            <div className="mt-5 flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={isGeneratingDraft || documents.length === 0}
                onClick={handleGenerateDraft20}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/12 px-3 py-1.5 text-xs font-medium whitespace-nowrap text-amber-800 transition-colors hover:bg-amber-500/20 disabled:opacity-40 dark:text-amber-300"
              >
                {isGeneratingDraft ? 'Synthesizing 20 Cases…' : 'Generate 20-Question Draft'}
              </button>

              <input
                ref={jsonlInputRef}
                type="file"
                accept=".jsonl,.ndjson,.json,.txt"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  if (file) void handleImportJsonl(file);
                }}
              />
              <button
                type="button"
                onClick={() => jsonlInputRef.current?.click()}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#E6E4DD] bg-white px-3 py-1.5 text-xs font-medium whitespace-nowrap text-zinc-700 transition-colors hover:bg-zinc-50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:bg-white/[0.08]"
              >
                <FileUp className="h-3.5 w-3.5" aria-hidden="true" />
                Import JSONL
              </button>

              <button
                type="button"
                disabled={!selectedDataset}
                onClick={handleExportJsonl}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#E6E4DD] bg-white px-3 py-1.5 text-xs font-medium whitespace-nowrap text-zinc-700 transition-colors hover:bg-zinc-50 disabled:opacity-40 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:bg-white/[0.08]"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Export JSONL
              </button>

              {selectedDataset && (
                <button
                  type="button"
                  onClick={() => setShowDatasetCases((v) => !v)}
                  className="ml-auto cursor-pointer font-mono text-[11px] font-medium text-amber-600 hover:text-amber-500 dark:text-amber-400"
                >
                  {showDatasetCases ? 'Hide Cases' : 'Review Cases'}
                </button>
              )}
            </div>
          </div>

          {/* Benchmark Strategy Runner */}
          <div className="glass-panel flex flex-col justify-between rounded-xl p-5">
            <div className="space-y-3.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                  Benchmark Run Strategy
                </h2>
                <button
                  type="button"
                  onClick={() => setShowReadmeModal((v) => !v)}
                  className="inline-flex cursor-pointer items-center gap-1.5 font-mono text-[11px] text-zinc-600 transition-colors hover:text-amber-600 dark:text-zinc-400 dark:hover:text-amber-400"
                >
                  <FileCode className="h-3.5 w-3.5" aria-hidden="true" />
                  README Export
                </button>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {STRATEGY_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => {
                      setStrategy(preset.config);
                      setRunName(preset.label);
                    }}
                    className={`cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium whitespace-nowrap transition-all duration-150 ${
                      runName === preset.label
                        ? 'border-amber-500/45 bg-amber-500/14 text-amber-800 dark:text-amber-300'
                        : 'border-[#E6E4DD] bg-white text-zinc-700 hover:bg-zinc-50 dark:border-white/[0.08] dark:bg-white/[0.03] dark:text-zinc-300 dark:hover:bg-white/[0.07]'
                    }`}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div className="space-y-2.5">
                <div>
                  <label htmlFor="eval-run-name" className="mb-1 block text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
                    Run Label
                  </label>
                  <input
                    id="eval-run-name"
                    type="text"
                    value={runName}
                    onChange={(e) => setRunName(e.target.value)}
                    className={fieldClass}
                  />
                </div>
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                  <div>
                    <label htmlFor="eval-chunk-select" className="mb-1 block text-[11px] text-zinc-500 dark:text-zinc-400">
                      Chunking
                    </label>
                    <select
                      id="eval-chunk-select"
                      value={strategy.chunkingStrategy}
                      onChange={(e) => {
                        const nextMode = e.target.value as ChunkingStrategy;
                        setStrategy({
                          ...strategy,
                          chunkingStrategy: nextMode,
                          chunkSize: nextMode === 'fixed' ? 512 : 600,
                          chunkOverlap: nextMode === 'fixed' ? 64 : 100,
                        });
                      }}
                      className={`${fieldClass} font-mono`}
                    >
                      <option value="semantic">Semantic (600/100)</option>
                      <option value="fixed">Fixed (512/64)</option>
                    </select>
                  </div>
                  <div>
                    <label htmlFor="eval-mode-select" className="mb-1 block text-[11px] text-zinc-500 dark:text-zinc-400">
                      Retrieval
                    </label>
                    <select
                      id="eval-mode-select"
                      value={strategy.retrievalMode}
                      onChange={(e) =>
                        setStrategy({ ...strategy, retrievalMode: e.target.value as RetrievalMode })
                      }
                      className={`${fieldClass} font-mono`}
                    >
                      <option value="hybrid">Hybrid RRF</option>
                      <option value="dense">Dense</option>
                      <option value="bm25">BM25</option>
                    </select>
                  </div>
                  <div>
                    <label htmlFor="eval-rerank-select" className="mb-1 block text-[11px] text-zinc-500 dark:text-zinc-400">
                      Reranker
                    </label>
                    <select
                      id="eval-rerank-select"
                      value={strategy.useReranker ? 'on' : 'off'}
                      onChange={(e) =>
                        setStrategy({ ...strategy, useReranker: e.target.value === 'on' })
                      }
                      className={`${fieldClass} font-mono`}
                    >
                      <option value="on">Enabled</option>
                      <option value="off">Disabled</option>
                    </select>
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <div className="font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
                {strategy.chunkingStrategy} ({strategy.chunkSize}/{strategy.chunkOverlap}) · Top-{strategy.topK} · Abstain &lt; {strategy.abstentionThreshold.toFixed(2)}
              </div>
              {isRunningEval ? (
                <button
                  type="button"
                  onClick={handleStopEvaluation}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/12 px-3.5 py-2 text-xs font-semibold whitespace-nowrap text-rose-600 hover:bg-rose-500/20 dark:text-rose-300"
                >
                  <Square className="h-3.5 w-3.5" aria-hidden="true" />
                  Stop Run
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!selectedDataset || documents.length === 0}
                  onClick={handleStartEvaluation}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold whitespace-nowrap text-zinc-950 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.28)] transition-all hover:bg-amber-400 active:scale-[0.98] disabled:opacity-40"
                >
                  <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                  Run Benchmark Suite
                </button>
              )}
            </div>
          </div>
        </section>

        {/* Collapsible Dataset Cases Reviewer */}
        {showDatasetCases && selectedDataset && (
          <section className="glass-panel rounded-xl p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                Dataset Cases Review — {selectedDataset.name}
              </h3>
              <span className="font-mono text-[11px] text-zinc-500">
                question · expected_answer · ground_truth_snippet · expected_page · is_unanswerable
              </span>
            </div>
            <div className="inset-well max-h-64 overflow-y-auto rounded-lg">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#E6E4DD] text-[11px] text-zinc-500 dark:border-white/[0.08]">
                    <th className="px-3 py-2.5">ID</th>
                    <th className="px-3 py-2.5">Question</th>
                    <th className="px-3 py-2.5">Type</th>
                    <th className="px-3 py-2.5 text-right">Page</th>
                    <th className="px-3 py-2.5 text-right">Remove</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E6E4DD] dark:divide-white/[0.06]">
                  {selectedDataset.cases.map((c: EvalCase) => (
                    <tr key={c.id}>
                      <td className="px-3 py-2 font-mono text-[11px] text-zinc-500">{c.id}</td>
                      <td className="px-3 py-2 text-zinc-900 dark:text-zinc-100">{c.question}</td>
                      <td className="px-3 py-2 font-mono text-[11px]">
                        <span
                          className={
                            c.is_unanswerable
                              ? 'text-amber-600 dark:text-amber-400'
                              : 'text-emerald-600 dark:text-emerald-400'
                          }
                        >
                          {c.is_unanswerable ? 'unanswerable' : 'answerable'}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-zinc-600 dark:text-zinc-400">
                        {c.expected_page ?? '—'}
                      </td>
                      <td className="px-3 py-2 text-right">
                        <button
                          type="button"
                          onClick={() => handleRemoveCaseFromDataset(c.id)}
                          aria-label={`Remove test case ${c.id}`}
                          className="cursor-pointer text-zinc-400 hover:text-rose-500"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* One-Click README Export Drawer */}
        {showReadmeModal && (
          <section className="glass-panel rounded-xl p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="font-display text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                  GitHub README Benchmark Export
                </h3>
                <p className="text-[11px] text-zinc-500 dark:text-zinc-400">
                  Paste directly into your repository README or engineering portfolio.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <CopyButton
                  text={readmeMarkdown}
                  label="Copy Markdown"
                  copiedLabel="Copied"
                  variant="primary"
                />
                <button
                  type="button"
                  onClick={handleDownloadReadme}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#E6E4DD] bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-200"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  Download .md
                </button>
              </div>
            </div>
            <pre className="inset-well max-h-60 overflow-auto rounded-lg p-3.5 font-mono text-[11px] leading-relaxed text-zinc-800 dark:text-zinc-200">
              {readmeMarkdown}
            </pre>
          </section>
        )}

        {/* Live KPI Strip */}
        <section aria-label="Evaluation KPI summary">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs">
              <span className="font-display font-semibold text-zinc-900 dark:text-zinc-100">
                {displayedRun ? displayedRun.name : 'Evaluation Metrics'}
              </span>
              {displayedRun && (
                <span className="font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
                  · {displayedRun.summary.completedCases}/{displayedRun.summary.totalCases} cases ·{' '}
                  {displayedRun.status}
                </span>
              )}
            </div>
            {runs.length > 0 && (
              <div className="flex items-center gap-2">
                <label htmlFor="select-eval-run" className="text-[11px] text-zinc-500">
                  Inspect Run:
                </label>
                <select
                  id="select-eval-run"
                  value={selectedRunId ?? ''}
                  onChange={(e) => setSelectedRunId(e.target.value || null)}
                  className="rounded-lg border border-[#E6E4DD] bg-white px-2.5 py-1 font-mono text-[11px] text-zinc-900 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-100"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name} ({r.summary.completedCases}/{r.summary.totalCases})
                    </option>
                  ))}
                </select>
                {selectedRunId && !isRunningEval && (
                  <button
                    type="button"
                    onClick={() => handleDeleteRun(selectedRunId)}
                    aria-label="Delete selected evaluation run"
                    className="cursor-pointer rounded-lg border border-[#E6E4DD] p-1.5 text-zinc-500 transition-colors hover:border-rose-500/50 hover:text-rose-500 dark:border-white/[0.1]"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {[
              {
                label: 'Hit Rate@K',
                value: displayedRun ? formatPct(displayedRun.summary.hitRateAtK) : '—',
                pct: displayedRun ? displayedRun.summary.hitRateAtK * 100 : null,
                barTone: 'bg-emerald-500',
                sub: displayedRun
                  ? `${displayedRun.summary.retrievalMissCount} misses`
                  : 'Retrieval recall',
                tone:
                  displayedRun && displayedRun.summary.hitRateAtK >= 0.8
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : 'text-zinc-950 dark:text-zinc-50',
              },
              {
                label: 'MRR',
                value: displayedRun ? displayedRun.summary.mrr.toFixed(3) : '—',
                pct: displayedRun ? displayedRun.summary.mrr * 100 : null,
                barTone: 'bg-amber-500',
                sub: 'Mean reciprocal rank',
                tone: 'text-zinc-950 dark:text-zinc-50',
              },
              {
                label: 'Groundedness',
                value: displayedRun ? formatPct(displayedRun.summary.avgGroundedness) : '—',
                pct: displayedRun ? displayedRun.summary.avgGroundedness * 100 : null,
                barTone: 'bg-emerald-500',
                sub: displayedRun
                  ? `Cit. Acc. ${formatPct(displayedRun.summary.avgCitationAccuracy)}`
                  : 'LLM-as-a-judge',
                tone:
                  displayedRun && displayedRun.summary.avgGroundedness >= 0.8
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : 'text-zinc-950 dark:text-zinc-50',
              },
              {
                label: 'Abstention Acc.',
                value: displayedRun ? formatPct(displayedRun.summary.abstentionAccuracy) : '—',
                pct: displayedRun ? displayedRun.summary.abstentionAccuracy * 100 : null,
                barTone: 'bg-sky-400',
                sub: displayedRun
                  ? `${displayedRun.summary.unanswerableCases} trap cases`
                  : 'Refusal precision',
                tone: 'text-zinc-950 dark:text-zinc-50',
              },
              {
                label: 'Latency P50 / P95',
                value: displayedRun
                  ? `${displayedRun.summary.latencyP50Ms} / ${displayedRun.summary.latencyP95Ms}ms`
                  : '—',
                pct: null,
                barTone: '',
                sub: 'End-to-end query',
                tone: 'text-zinc-950 dark:text-zinc-50',
              },
              {
                label: 'Est. Token Cost',
                value: displayedRun ? `$${displayedRun.summary.totalCostUsd.toFixed(5)}` : '—',
                pct: null,
                barTone: '',
                sub: displayedRun
                  ? `${displayedRun.summary.totalTokens.toLocaleString()} tok`
                  : 'Embed + LLM',
                tone: 'text-zinc-950 dark:text-zinc-50',
              },
            ].map((kpi) => (
              <div key={kpi.label} className="glass-panel rounded-xl p-4">
                <div className="text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
                  {kpi.label}
                </div>
                <div className={`mt-1.5 font-mono text-lg font-semibold tabular-nums ${kpi.tone}`}>
                  {kpi.value}
                </div>
                {kpi.pct !== null && (
                  <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-zinc-200/80 dark:bg-white/[0.07]">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${kpi.barTone}`}
                      style={{ width: `${Math.max(2, Math.min(100, kpi.pct))}%` }}
                    />
                  </div>
                )}
                <div className="mt-1.5 font-mono text-[10px] tabular-nums text-zinc-500 dark:text-zinc-400">
                  {kpi.sub}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Visual Side-by-Side A/B Benchmark Chart */}
        {runs.length >= 2 && (
          <section className="glass-panel rounded-xl p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                Side-by-Side A/B Benchmark Comparison
              </h2>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  aria-label="Select Run A"
                  value={compareRunAId}
                  onChange={(e) => setCompareRunAId(e.target.value)}
                  className="rounded-lg border border-[#E6E4DD] bg-white px-2.5 py-1 font-mono text-[11px] dark:border-white/[0.1] dark:bg-black/40"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      A: {r.name}
                    </option>
                  ))}
                </select>
                <span className="font-mono text-[11px] text-zinc-500">vs.</span>
                <select
                  aria-label="Select Run B"
                  value={compareRunBId}
                  onChange={(e) => setCompareRunBId(e.target.value)}
                  className="rounded-lg border border-[#E6E4DD] bg-white px-2.5 py-1 font-mono text-[11px] dark:border-white/[0.1] dark:bg-black/40"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      B: {r.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {compareRunA && compareRunB && (
              <BenchmarkComparisonChart runA={compareRunA} runB={compareRunB} />
            )}
          </section>
        )}

        {/* Failure Analysis & Live Results Table */}
        <section className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              Case-by-Case Results &amp; Failure Analysis
            </h2>

            <div
              role="group"
              aria-label="Failure analysis filter"
              className="inset-well flex flex-wrap items-center gap-0.5 rounded-lg p-1"
            >
              {[
                { id: 'all', label: `All (${runResults.length})` },
                {
                  id: 'retrieval_miss',
                  label: `Retrieval Misses (${runResults.filter((r) => !r.isUnanswerable && !r.hitAtK).length})`,
                },
                {
                  id: 'hallucinated_citation',
                  label: `Hallucinated Citations (${runResults.filter((r) => r.hasHallucinatedCitation).length})`,
                },
                {
                  id: 'abstention_fail',
                  label: `Abstention Fails (${runResults.filter((r) => !r.abstentionCorrect).length})`,
                },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFailureFilter(tab.id as FailureFilter)}
                  className={`cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-medium whitespace-nowrap transition-colors ${
                    failureFilter === tab.id
                      ? 'bg-amber-500 text-zinc-950 shadow-xs'
                      : 'text-zinc-600 hover:text-zinc-950 dark:text-zinc-400 dark:hover:text-zinc-100'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="glass-panel overflow-hidden rounded-xl">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#E6E4DD] bg-[#F7F6F2]/70 text-[11px] font-medium text-zinc-500 dark:border-white/[0.08] dark:bg-white/[0.02] dark:text-zinc-400">
                    <th className="w-8 px-2 py-3" />
                    <th className="px-3 py-3">Question</th>
                    <th className="px-3 py-3">Hit@K / RR</th>
                    <th className="px-3 py-3">Grounded</th>
                    <th className="px-3 py-3">Citations</th>
                    <th className="px-3 py-3">Abstention</th>
                    <th className="px-4 py-3 text-right">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E6E4DD] dark:divide-white/[0.06]">
                  {filteredResults.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-10 text-center text-zinc-500 dark:text-zinc-400">
                        {runResults.length === 0
                          ? 'Generate a 20-question draft from your indexed documents or import a JSONL dataset, then click "Run Benchmark Suite" to stream live results.'
                          : 'Zero rows match this failure filter.'}
                      </td>
                    </tr>
                  ) : (
                    filteredResults.map((row) => {
                      const expanded = expandedRowId === row.id;
                      return (
                        <React.Fragment key={row.id}>
                          <tr className="transition-colors hover:bg-[#F7F6F2]/70 dark:hover:bg-white/[0.03]">
                            <td className="px-2 py-2.5">
                              <button
                                type="button"
                                onClick={() => setExpandedRowId(expanded ? null : row.id)}
                                aria-label={`Toggle details for ${row.caseId}`}
                                className="cursor-pointer rounded p-1 text-zinc-500 hover:bg-zinc-200/60 hover:text-zinc-900 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100"
                              >
                                {expanded ? (
                                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                                ) : (
                                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                                )}
                              </button>
                            </td>
                            <td className="max-w-md px-3 py-2.5">
                              <div className="truncate font-medium text-zinc-950 dark:text-zinc-100">
                                {row.question}
                              </div>
                              <div className="mt-0.5 font-mono text-[10px] text-zinc-500 dark:text-zinc-400">
                                {row.caseId} · {row.isUnanswerable ? 'TRAP (unanswerable)' : `exp p.${row.expectedPage ?? '?'}`} · got p.[{row.retrievedPages.join(', ')}]
                              </div>
                            </td>
                            <td className="px-3 py-2.5 font-mono tabular-nums">
                              {row.isUnanswerable ? (
                                <span className="text-zinc-500">N/A</span>
                              ) : row.hitAtK ? (
                                <span className="text-emerald-600 dark:text-emerald-400">
                                  HIT ({row.reciprocalRank.toFixed(2)})
                                </span>
                              ) : (
                                <span className="text-rose-600 dark:text-rose-400">MISS (0.00)</span>
                              )}
                            </td>
                            <td className="px-3 py-2.5 font-mono tabular-nums">
                              <span
                                className={
                                  row.groundednessScore >= 0.75
                                    ? 'text-emerald-600 dark:text-emerald-400'
                                    : row.groundednessScore >= 0.4
                                      ? 'text-amber-600 dark:text-amber-400'
                                      : 'text-rose-600 dark:text-rose-400'
                                }
                              >
                                {row.groundednessScore.toFixed(2)}
                              </span>
                            </td>
                            <td className="px-3 py-2.5 font-mono tabular-nums">
                              {row.hasHallucinatedCitation ? (
                                <span className="text-rose-600 dark:text-rose-400">HALLUCINATED</span>
                              ) : (
                                <span className="text-zinc-700 dark:text-zinc-300">
                                  {row.citationAccuracyScore.toFixed(2)}
                                </span>
                              )}
                            </td>
                            <td className="px-3 py-2.5 font-mono">
                              <span
                                className={
                                  row.abstentionCorrect
                                    ? 'text-emerald-600 dark:text-emerald-400'
                                    : 'text-rose-600 dark:text-rose-400'
                                }
                              >
                                {row.abstentionCorrect ? 'PASS' : 'FAIL'}
                              </span>
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-zinc-700 dark:text-zinc-300">
                              {row.latencyMs}ms
                            </td>
                          </tr>
                          {expanded && (
                            <tr className="bg-[#F7F6F2]/70 dark:bg-black/30">
                              <td colSpan={7} className="px-6 py-4">
                                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                                  <div>
                                    <div className="font-mono text-[11px] font-semibold text-zinc-500">
                                      Expected Answer &amp; Ground-Truth Snippet
                                    </div>
                                    <p className="mt-1.5 text-xs leading-relaxed text-zinc-800 dark:text-zinc-200">
                                      {row.expectedAnswer}
                                    </p>
                                    {row.groundTruthSnippet && (
                                      <p className="mt-2 font-mono text-[11px] text-zinc-500">
                                        Snippet: &ldquo;{row.groundTruthSnippet}&rdquo;
                                      </p>
                                    )}
                                  </div>
                                  <div>
                                    <div className="font-mono text-[11px] font-semibold text-zinc-500">
                                      Actual Answer &amp; Judge Verdict
                                    </div>
                                    <p className="mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-zinc-800 dark:text-zinc-200">
                                      {row.actualAnswer || row.error || '(empty)'}
                                    </p>
                                    <p className="mt-2 font-mono text-[11px] text-amber-700 dark:text-amber-300">
                                      Judge: {row.judgeRationale}
                                    </p>
                                  </div>
                                </div>
                              </td>
                            </tr>
                          )}
                        </React.Fragment>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
