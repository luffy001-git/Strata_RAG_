import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  FileText,
  RefreshCw,
  Search,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import { SUPPORTED_FORMAT_SUMMARY } from '../../core/ingestion/parser';
import { ingestDocumentPipeline, reindexDocumentPipeline } from '../../core/ingestion/pipeline';
import type {
  Chunk,
  ChunkingStrategy,
  Document,
  IngestionProgressEvent,
} from '../../domain/schemas';
import type { IRagRepository } from '../../infrastructure/db/repository';
import { GEMINI_NATIVE_MODELS, GEMINI_NATIVE_PROFILE_ID } from '../../infrastructure/llm/presets';
import { loadRouterConfig, saveRouterConfig } from '../../infrastructure/llm/routerService';
import { CopyButton } from '../telemetry/CopyButton';
import { DocumentChunkMiniMap } from '../telemetry/DocumentChunkMiniMap';
import {
  ExecutionPipelineStrip,
  type PipelineStageNode,
} from '../telemetry/ExecutionPipelineStrip';

interface CorpusInspectorProps {
  repository: IRagRepository;
  documents: Document[];
  onCorpusChanged: () => Promise<void>;
}

const PIPELINE_STAGES: Array<{ key: IngestionProgressEvent['stage']; label: string }> = [
  { key: 'hashing', label: 'Hash' },
  { key: 'parsing', label: 'Parse' },
  { key: 'chunking', label: 'Chunk' },
  { key: 'embedding', label: 'Embed' },
  { key: 'indexing', label: 'Index' },
];

export function CorpusInspector({
  repository,
  documents,
  onCorpusChanged,
}: CorpusInspectorProps) {
  const [chunkingStrategy, setChunkingStrategy] = useState<ChunkingStrategy>('semantic');
  const [chunkSize, setChunkSize] = useState(600);
  const [chunkOverlap, setChunkOverlap] = useState(100);

  const [isDragging, setIsDragging] = useState(false);
  const [isIngesting, setIsIngesting] = useState(false);
  const [progress, setProgress] = useState<IngestionProgressEvent | null>(null);
  const [stageTimings, setStageTimings] = useState<Record<string, number>>({});
  const [ingestError, setIngestError] = useState<string | null>(null);

  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [docChunks, setDocChunks] = useState<Chunk[]>([]);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [chunkFilter, setChunkFilter] = useState('');

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const lastStageRef = useRef<{ stage: string | null; at: number }>({ stage: null, at: 0 });
  const chunkRowRefs = useRef<Map<string, HTMLButtonElement>>(new Map());

  useEffect(() => {
    if (!selectedDocId && documents.length > 0) {
      setSelectedDocId(documents[0].id);
    } else if (selectedDocId && !documents.some((d) => d.id === selectedDocId)) {
      setSelectedDocId(documents[0]?.id ?? null);
    }
  }, [documents, selectedDocId]);

  useEffect(() => {
    let active = true;
    if (!selectedDocId) {
      setDocChunks([]);
      setSelectedChunkId(null);
      return;
    }
    repository.listChunksByDocument(selectedDocId).then((chunks) => {
      if (!active) return;
      setDocChunks(chunks);
      setSelectedChunkId((prev) =>
        prev && chunks.some((c) => c.id === prev) ? prev : chunks[0]?.id ?? null
      );
    });
    return () => {
      active = false;
    };
  }, [selectedDocId, documents, repository]);

  const selectedDoc = useMemo(
    () => documents.find((d) => d.id === selectedDocId) ?? null,
    [documents, selectedDocId]
  );

  const filteredChunks = useMemo(() => {
    const q = chunkFilter.trim().toLowerCase();
    if (!q) return docChunks;
    return docChunks.filter(
      (c) =>
        c.content.toLowerCase().includes(q) ||
        c.sectionHeader.toLowerCase().includes(q) ||
        c.id.toLowerCase().includes(q)
    );
  }, [docChunks, chunkFilter]);

  const filteredChunkIdSet = useMemo(
    () => new Set(filteredChunks.map((c) => c.id)),
    [filteredChunks]
  );

  const selectedChunk = useMemo(
    () => docChunks.find((c) => c.id === selectedChunkId) ?? null,
    [docChunks, selectedChunkId]
  );

  const trackProgress = (ev: IngestionProgressEvent) => {
    const now = performance.now();
    const prev = lastStageRef.current;
    if (prev.stage && prev.stage !== ev.stage) {
      const elapsed = Math.max(1, Math.round(now - prev.at));
      const prevStage = prev.stage;
      setStageTimings((map) => ({ ...map, [prevStage]: elapsed }));
    }
    if (prev.stage !== ev.stage) {
      lastStageRef.current = { stage: ev.stage, at: now };
    }
    setProgress(ev);
  };

  const runFileIngestion = async (files: File[]) => {
    if (files.length === 0) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsIngesting(true);
    setIngestError(null);
    setStageTimings({});
    lastStageRef.current = { stage: 'hashing', at: performance.now() };

    try {
      let lastDocId: string | null = null;
      for (const file of files) {
        const result = await ingestDocumentPipeline({
          file,
          repository,
          chunkingStrategy,
          chunkSize,
          chunkOverlap,
          onProgress: trackProgress,
          signal: controller.signal,
        });
        lastDocId = result.document.id;
      }
      await onCorpusChanged();
      if (lastDocId) setSelectedDocId(lastDocId);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setProgress((prev) =>
          prev ? { ...prev, stage: 'cancelled', message: 'Ingestion cancelled by user.' } : null
        );
      } else {
        const msg = err instanceof Error ? err.message : 'Document ingestion failed.';
        setIngestError(msg);
        setProgress((prev) =>
          prev ? { ...prev, stage: 'error', message: `Failed during ${prev.stage} stage.` } : null
        );
      }
    } finally {
      setIsIngesting(false);
      abortRef.current = null;
    }
  };

  const handleReindexSelected = async (doc: Document) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsIngesting(true);
    setIngestError(null);
    setStageTimings({});
    lastStageRef.current = { stage: 'hashing', at: performance.now() };

    try {
      const updated = await reindexDocumentPipeline({
        document: doc,
        repository,
        chunkingStrategy,
        chunkSize,
        chunkOverlap,
        onProgress: trackProgress,
        signal: controller.signal,
      });
      await onCorpusChanged();
      setSelectedDocId(updated.document.id);
      setDocChunks(updated.chunks);
      setSelectedChunkId(updated.chunks[0]?.id ?? null);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setProgress((prev) =>
          prev ? { ...prev, stage: 'cancelled', message: 'Re-indexing cancelled.' } : null
        );
      } else {
        const msg = err instanceof Error ? err.message : 'Re-indexing failed.';
        setIngestError(msg);
        setProgress((prev) =>
          prev ? { ...prev, stage: 'error', message: `Re-indexing failed during ${prev.stage} stage.` } : null
        );
      }
    } finally {
      setIsIngesting(false);
      abortRef.current = null;
    }
  };

  const handleDeleteDoc = async (doc: Document) => {
    await repository.deleteDocument(doc.id);
    await onCorpusChanged();
  };

  const handleJumpToChunk = (chunkId: string) => {
    setSelectedChunkId(chunkId);
    const btn = chunkRowRefs.current.get(chunkId);
    if (btn) {
      btn.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  };

  const pipelineNodes = useMemo<PipelineStageNode[]>(() => {
    if (!progress) return [];
    const activeStageIndex = PIPELINE_STAGES.findIndex((s) => s.key === progress.stage);
    const allDone = progress.stage === 'complete' || progress.stage === 'deduplicated';
    const isErr = progress.stage === 'error' || progress.stage === 'cancelled';

    return PIPELINE_STAGES.map((stage, idx) => {
      if (allDone || activeStageIndex > idx) {
        return {
          id: stage.key,
          label: stage.label,
          status: 'done',
          latencyMs: stageTimings[stage.key] ?? null,
        };
      }
      if (progress.stage === stage.key) {
        return { id: stage.key, label: stage.label, status: 'active' };
      }
      if (isErr && lastStageRef.current.stage === stage.key) {
        return { id: stage.key, label: stage.label, status: 'error' };
      }
      return { id: stage.key, label: stage.label, status: 'pending' };
    });
  }, [progress, stageTimings]);

  const selectedOverlapLen = selectedChunk
    ? Math.max(0, selectedChunk.overlapEnd - selectedChunk.overlapStart)
    : 0;

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-7xl space-y-6">
        {/* Ingestion Dropzone + Chunker Config */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_360px]">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              const dropped = Array.from(e.dataTransfer.files);
              void runFileIngestion(dropped);
            }}
            className={`glass-panel flex flex-col justify-between rounded-xl p-5 transition-all duration-150 ${
              isDragging
                ? 'border-amber-500 bg-amber-500/[0.08] shadow-[0_0_24px_rgba(245,158,11,0.16)]'
                : ''
            }`}
          >
            <div>
              <h2 className="font-display text-sm font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                Document Ingestion Pipeline
              </h2>
              <p className="mt-1.5 max-w-2xl text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                Drop or select {SUPPORTED_FORMAT_SUMMARY}. SHA-256 content hashing enforces idempotent deduplication before chunking and vector embedding.
              </p>
            </div>

            <div className="mt-5 flex flex-wrap items-center gap-3">
              <input
                ref={fileInputRef}
                type="file"
                multiple
                className="hidden"
                onChange={(e) => {
                  const chosen = Array.from(e.target.files ?? []);
                  e.target.value = '';
                  void runFileIngestion(chosen);
                }}
              />
              <button
                type="button"
                disabled={isIngesting}
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold whitespace-nowrap text-zinc-950 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.28)] transition-all hover:bg-amber-400 active:scale-[0.98] disabled:opacity-45"
              >
                <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                Upload Documents
              </button>
              <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                or drag &amp; drop files anywhere on this panel
              </span>
            </div>
          </div>

          {/* Chunking Parameters */}
          <div className="glass-panel space-y-3.5 rounded-xl p-5">
            <div className="text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              Chunker Configuration
            </div>

            <div className="inset-well grid grid-cols-2 gap-0.5 rounded-lg p-1">
              {(['semantic', 'fixed'] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setChunkingStrategy(s)}
                  className={`cursor-pointer rounded-md px-2.5 py-1.5 text-[11px] font-medium whitespace-nowrap transition-all duration-150 ${
                    chunkingStrategy === s
                      ? 'bg-amber-500 text-zinc-950 shadow-xs'
                      : 'text-zinc-600 hover:text-zinc-950 dark:text-zinc-400 dark:hover:text-zinc-100'
                  }`}
                >
                  {s === 'semantic' ? 'Semantic Structure' : 'Fixed Sliding'}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label
                  htmlFor="chunk-size-input"
                  className="mb-1 block text-[11px] font-medium text-zinc-600 dark:text-zinc-400"
                >
                  Chunk Size (chars)
                </label>
                <input
                  id="chunk-size-input"
                  type="number"
                  min={200}
                  max={2400}
                  step={50}
                  value={chunkSize}
                  onChange={(e) => setChunkSize(Math.max(200, Number(e.target.value) || 600))}
                  className="w-full rounded-lg border border-[#E6E4DD] bg-[#F7F6F2] px-3 py-1.5 font-mono text-xs tabular-nums text-zinc-900 focus:border-amber-500 focus:bg-white focus:outline-none dark:border-white/[0.1] dark:bg-black/40 dark:text-zinc-100"
                />
              </div>
              <div>
                <label
                  htmlFor="chunk-overlap-input"
                  className="mb-1 block text-[11px] font-medium text-zinc-600 dark:text-zinc-400"
                >
                  Overlap (chars)
                </label>
                <input
                  id="chunk-overlap-input"
                  type="number"
                  min={0}
                  max={500}
                  step={20}
                  value={chunkOverlap}
                  onChange={(e) => setChunkOverlap(Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-[#E6E4DD] bg-[#F7F6F2] px-3 py-1.5 font-mono text-xs tabular-nums text-zinc-900 focus:border-amber-500 focus:bg-white focus:outline-none dark:border-white/[0.1] dark:bg-black/40 dark:text-zinc-100"
                />
              </div>
            </div>
          </div>
        </section>

        {/* Live Animated Ingestion Pipeline Strip */}
        {progress && (
          <section aria-live="polite">
            <ExecutionPipelineStrip
              stages={pipelineNodes}
              subtitle={`${progress.fileName} · ${progress.message} · ${progress.chunkCount} chunks · ${progress.elapsedMs}ms · ${progress.throughputChunksPerSec} chk/s`}
              rightAction={
                isIngesting ? (
                  <button
                    type="button"
                    onClick={() => abortRef.current?.abort()}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 font-mono text-[11px] font-medium text-rose-600 transition-colors hover:bg-rose-500/20 dark:text-rose-300"
                  >
                    <Square className="h-2.5 w-2.5" aria-hidden="true" />
                    Cancel
                  </button>
                ) : null
              }
            />
          </section>
        )}

        {ingestError && (
          <div
            role="alert"
            className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-700 dark:text-rose-300"
          >
            <div className="flex min-w-0 flex-1 items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" aria-hidden="true" />
              <span className="flex-1 break-words">{ingestError}</span>
            </div>
            {loadRouterConfig().routing.embedding.providerId !== GEMINI_NATIVE_PROFILE_ID && (
              <button
                type="button"
                onClick={() => {
                  const current = loadRouterConfig();
                  saveRouterConfig({
                    ...current,
                    routing: {
                      ...current.routing,
                      embedding: {
                        providerId: GEMINI_NATIVE_PROFILE_ID,
                        modelId: GEMINI_NATIVE_MODELS.embedding,
                      },
                    },
                  });
                  setIngestError(null);
                  setProgress(null);
                }}
                className="shrink-0 cursor-pointer rounded-lg bg-amber-500 px-3 py-1.5 text-[11px] font-semibold whitespace-nowrap text-zinc-950 hover:bg-amber-400"
              >
                Switch Embeddings to Gemini Native
              </button>
            )}
          </div>
        )}

        {/* Indexed Documents Table */}
        <section className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              Indexed Corpus ({documents.length})
            </h2>
            <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
              Select a document to inspect chunk distribution &amp; overlap seams
            </span>
          </div>

          <div className="glass-panel overflow-hidden rounded-xl">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#E6E4DD] bg-[#F7F6F2]/70 text-[11px] font-medium text-zinc-500 dark:border-white/[0.08] dark:bg-white/[0.02] dark:text-zinc-400">
                    <th className="px-4 py-3">Document</th>
                    <th className="px-3 py-3">SHA-256 Digest</th>
                    <th className="px-3 py-3">Strategy</th>
                    <th className="px-3 py-3 text-right">Pages</th>
                    <th className="px-3 py-3 text-right">Chunks</th>
                    <th className="px-3 py-3 text-right">Tokens</th>
                    <th className="px-4 py-3 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E6E4DD] dark:divide-white/[0.06]">
                  {documents.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-10 text-center">
                        <div className="mx-auto flex max-w-sm flex-col items-center gap-2 text-zinc-500 dark:text-zinc-400">
                          <FileText className="h-5 w-5 text-zinc-400" aria-hidden="true" />
                          <span>
                            No documents indexed yet. Upload or drop a document above to generate embeddings and explore chunks.
                          </span>
                        </div>
                      </td>
                    </tr>
                  ) : (
                    documents.map((doc) => {
                      const selected = doc.id === selectedDocId;
                      return (
                        <tr
                          key={doc.id}
                          className={`transition-colors ${
                            selected
                              ? 'bg-amber-500/[0.08] dark:bg-amber-500/[0.09]'
                              : 'hover:bg-[#F7F6F2]/70 dark:hover:bg-white/[0.03]'
                          }`}
                        >
                          <td className="px-4 py-3">
                            <button
                              type="button"
                              onClick={() => setSelectedDocId(doc.id)}
                              className="cursor-pointer text-left"
                            >
                              <div className="font-medium text-zinc-950 dark:text-zinc-50">
                                {doc.title}
                              </div>
                              <div className="mt-0.5 font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                                {doc.fileName} · {(doc.byteSize / 1024).toFixed(1)} KB
                              </div>
                            </button>
                          </td>
                          <td className="px-3 py-3">
                            <CopyButton
                              text={doc.contentHash}
                              label={doc.contentHash.slice(0, 12)}
                              copiedLabel="Copied"
                              variant="ghost"
                              size="xs"
                              className="font-mono"
                            />
                          </td>
                          <td className="px-3 py-3 font-mono text-[11px] text-zinc-700 dark:text-zinc-300">
                            {doc.chunkingStrategy} ({doc.chunkSize}/{doc.chunkOverlap})
                          </td>
                          <td className="px-3 py-3 text-right font-mono tabular-nums text-zinc-700 dark:text-zinc-300">
                            {doc.pageCount}
                          </td>
                          <td className="px-3 py-3 text-right font-mono font-medium tabular-nums text-zinc-950 dark:text-zinc-100">
                            {doc.chunkCount}
                          </td>
                          <td className="px-3 py-3 text-right font-mono tabular-nums text-zinc-700 dark:text-zinc-300">
                            {doc.totalTokens.toLocaleString()}
                          </td>
                          <td className="px-4 py-3 text-right">
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={isIngesting}
                                onClick={() => handleReindexSelected(doc)}
                                title={`Re-index using ${chunkingStrategy} (${chunkSize}/${chunkOverlap})`}
                                className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[#E6E4DD] bg-white px-2.5 py-1 text-[11px] font-medium whitespace-nowrap text-zinc-700 transition-colors hover:border-amber-500/50 hover:text-amber-700 disabled:opacity-40 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-amber-500/40 dark:hover:text-amber-300"
                              >
                                <RefreshCw className="h-3 w-3" aria-hidden="true" />
                                Re-index
                              </button>
                              <button
                                type="button"
                                disabled={isIngesting}
                                onClick={() => handleDeleteDoc(doc)}
                                aria-label={`Delete document ${doc.title}`}
                                className="cursor-pointer rounded-md border border-[#E6E4DD] p-1.5 text-zinc-500 transition-colors hover:border-rose-500/50 hover:bg-rose-500/10 hover:text-rose-500 disabled:opacity-40 dark:border-white/[0.1]"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Interactive Chunk Mini-Map & Boundary Overlap Viewer */}
        {selectedDoc && (
          <section className="space-y-3.5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                  Interactive Chunk Inspector — {selectedDoc.title}
                </h2>
                <div className="mt-0.5 font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                  Overlapping token spans inherited from the preceding chunk are tinted amber.
                </div>
              </div>
              <div className="relative">
                <Search
                  className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-zinc-400"
                  aria-hidden="true"
                />
                <input
                  type="search"
                  value={chunkFilter}
                  onChange={(e) => setChunkFilter(e.target.value)}
                  placeholder="Filter chunks by text, heading, or ID…"
                  aria-label="Filter chunks"
                  className="w-64 rounded-lg border border-[#E6E4DD] bg-white py-1.5 pr-3 pl-8 text-xs text-zinc-900 placeholder:text-zinc-400 focus:border-amber-500 focus:outline-none dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-100"
                />
              </div>
            </div>

            {/* Visual Document Mini-Map */}
            <DocumentChunkMiniMap
              chunks={docChunks}
              filteredIds={filteredChunkIdSet}
              selectedChunkId={selectedChunkId}
              onSelectChunk={handleJumpToChunk}
            />

            <div className="glass-panel grid grid-cols-1 overflow-hidden rounded-xl lg:grid-cols-[336px_1fr]">
              {/* Chunk list */}
              <div className="max-h-[440px] divide-y divide-[#E6E4DD] overflow-y-auto border-b border-[#E6E4DD] bg-[#F7F6F2]/60 dark:divide-white/[0.06] dark:border-white/[0.08] dark:bg-black/20 lg:border-r lg:border-b-0">
                {filteredChunks.map((chunk) => {
                  const active = chunk.id === selectedChunkId;
                  const ovChars = Math.max(0, chunk.overlapEnd - chunk.overlapStart);
                  return (
                    <button
                      key={chunk.id}
                      ref={(el) => {
                        if (el) chunkRowRefs.current.set(chunk.id, el);
                        else chunkRowRefs.current.delete(chunk.id);
                      }}
                      type="button"
                      onClick={() => setSelectedChunkId(chunk.id)}
                      className={`block w-full cursor-pointer px-4 py-3 text-left transition-colors ${
                        active
                          ? 'bg-amber-500/12 dark:bg-amber-500/12'
                          : 'hover:bg-white/70 dark:hover:bg-white/[0.03]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
                        <span
                          className={`font-semibold ${
                            active
                              ? 'text-amber-700 dark:text-amber-300'
                              : 'text-zinc-900 dark:text-zinc-100'
                          }`}
                        >
                          #{String(chunk.chunkIndex + 1).padStart(2, '0')} · p.{chunk.pageNumber}
                        </span>
                        <div className="flex items-center gap-1.5">
                          {ovChars > 0 && (
                            <span className="rounded-full border border-amber-500/35 bg-amber-500/12 px-1.5 py-0 text-[9px] font-medium text-amber-700 dark:text-amber-300">
                              +{ovChars}c
                            </span>
                          )}
                          <span className="text-zinc-500">{chunk.tokenCount} tok</span>
                        </div>
                      </div>
                      <div className="mt-0.5 truncate text-[11px] font-medium text-zinc-600 dark:text-zinc-400">
                        {chunk.sectionHeader || 'Unheaded Section'}
                      </div>
                      <div className="mt-1 line-clamp-2 font-mono text-[11px] text-zinc-500">
                        {chunk.content}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Selected Chunk Inspector */}
              <div className="flex flex-col p-5">
                {selectedChunk ? (
                  <>
                    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#E6E4DD] pb-3.5 dark:border-white/[0.08]">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-xs font-semibold text-zinc-950 dark:text-zinc-50">
                            {selectedChunk.id}
                          </span>
                          {selectedOverlapLen > 0 && (
                            <span className="rounded-full border border-amber-500/40 bg-amber-500/14 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                              Overlap: {selectedOverlapLen} chars
                            </span>
                          )}
                        </div>
                        <div className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
                          {selectedChunk.sectionHeader || 'No Section Header'}
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <CopyButton
                          text={selectedChunk.content}
                          label="Copy Chunk"
                          copiedLabel="Copied"
                          size="xs"
                        />
                      </div>
                    </div>

                    <div className="mt-3 flex flex-wrap items-center gap-2.5 font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
                      <span>Page {selectedChunk.pageNumber}</span>
                      <span aria-hidden="true">·</span>
                      <span>{selectedChunk.tokenCount} tokens</span>
                      <span aria-hidden="true">·</span>
                      <span>
                        Chars [{selectedChunk.charStart}..{selectedChunk.charEnd}]
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>Vec {selectedChunk.embedding.length}d</span>
                    </div>

                    <div className="inset-well mt-4 flex-1 overflow-y-auto rounded-xl p-4 whitespace-pre-wrap font-mono text-xs leading-relaxed text-zinc-800 dark:text-zinc-200">
                      {selectedOverlapLen > 0 ? (
                        <>
                          <mark className="rounded bg-amber-500/20 px-1 py-0.5 text-amber-900 ring-1 ring-amber-500/35 dark:text-amber-200">
                            {selectedChunk.content.slice(
                              selectedChunk.overlapStart,
                              selectedChunk.overlapEnd
                            )}
                          </mark>
                          <span>{selectedChunk.content.slice(selectedChunk.overlapEnd)}</span>
                        </>
                      ) : (
                        selectedChunk.content
                      )}
                    </div>
                  </>
                ) : (
                  <div className="text-xs text-zinc-500">Select a chunk to inspect its boundaries.</div>
                )}
              </div>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
