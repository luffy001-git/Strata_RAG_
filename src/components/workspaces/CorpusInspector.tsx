import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Copy,
  FileText,
  RefreshCw,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import { SAMPLE_TECHNICAL_SPEC, SUPPORTED_FORMAT_SUMMARY } from '../../core/ingestion/parser';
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

interface CorpusInspectorProps {
  repository: IRagRepository;
  documents: Document[];
  onCorpusChanged: () => Promise<void>;
}

const PIPELINE_STAGES: Array<{ key: IngestionProgressEvent['stage']; label: string }> = [
  { key: 'hashing', label: 'Hashing' },
  { key: 'parsing', label: 'Parsing Pages' },
  { key: 'chunking', label: 'Chunking' },
  { key: 'embedding', label: 'Generating Embeddings' },
  { key: 'indexing', label: 'Indexing to DB' },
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
  const [ingestError, setIngestError] = useState<string | null>(null);

  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [docChunks, setDocChunks] = useState<Chunk[]>([]);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [chunkFilter, setChunkFilter] = useState('');
  const [copiedHash, setCopiedHash] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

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

  const selectedChunk = useMemo(
    () => docChunks.find((c) => c.id === selectedChunkId) ?? null,
    [docChunks, selectedChunkId]
  );

  const runFileIngestion = async (files: File[]) => {
    if (files.length === 0) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsIngesting(true);
    setIngestError(null);

    try {
      let lastDocId: string | null = null;
      for (const file of files) {
        const result = await ingestDocumentPipeline({
          file,
          repository,
          chunkingStrategy,
          chunkSize,
          chunkOverlap,
          onProgress: (ev) => setProgress(ev),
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

  const handleIngestSampleSpec = async () => {
    const file = new File([SAMPLE_TECHNICAL_SPEC.content], SAMPLE_TECHNICAL_SPEC.fileName, {
      type: SAMPLE_TECHNICAL_SPEC.mimeType,
    });
    await runFileIngestion([file]);
  };

  const handleReindexSelected = async (doc: Document) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsIngesting(true);
    setIngestError(null);

    try {
      const updated = await reindexDocumentPipeline({
        document: doc,
        repository,
        chunkingStrategy,
        chunkSize,
        chunkOverlap,
        onProgress: (ev) => setProgress(ev),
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

  const handleCopyHash = async (hash: string) => {
    await navigator.clipboard.writeText(hash);
    setCopiedHash(hash);
    setTimeout(() => setCopiedHash(null), 1500);
  };

  const activeStageIndex = progress
    ? PIPELINE_STAGES.findIndex((s) => s.key === progress.stage)
    : -1;

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto bg-white p-6 dark:bg-[#09090B]">
      <div className="mx-auto w-full max-w-7xl space-y-6">
        {/* Ingestion Controls + Dropzone */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_340px]">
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
            className={`flex flex-col justify-between border p-5 transition-colors ${
              isDragging
                ? 'border-emerald-500 bg-emerald-500/5'
                : 'border-zinc-200 bg-zinc-50/60 dark:border-zinc-800 dark:bg-[#111113]'
            }`}
          >
            <div>
              <h2 className="text-sm font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                Document Ingestion Pipeline
              </h2>
              <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
                Drop or select {SUPPORTED_FORMAT_SUMMARY}. SHA-256 content hashing enforces idempotent deduplication before embedding.
              </p>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-2.5">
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
                className="inline-flex items-center gap-2 bg-zinc-900 px-3.5 py-2 text-xs font-medium whitespace-nowrap text-white transition-colors hover:bg-zinc-800 disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                Upload Documents
              </button>
              <button
                type="button"
                disabled={isIngesting}
                onClick={handleIngestSampleSpec}
                className="inline-flex items-center gap-2 border border-zinc-300 bg-white px-3.5 py-2 text-xs font-medium whitespace-nowrap text-zinc-800 transition-colors hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-200 dark:hover:bg-zinc-900"
              >
                <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                Ingest Sample Technical Spec
              </button>
            </div>
          </div>

          {/* Chunking Parameters */}
          <div className="space-y-3 border border-zinc-200 bg-zinc-50/60 p-4 dark:border-zinc-800 dark:bg-[#111113]">
            <div className="text-xs font-semibold text-zinc-800 dark:text-zinc-200">
              Chunker Configuration
            </div>

            <div className="grid grid-cols-2 border border-zinc-200 bg-white p-0.5 dark:border-zinc-800 dark:bg-[#09090B]">
              {(['semantic', 'fixed'] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setChunkingStrategy(s)}
                  className={`px-2 py-1.5 text-[11px] font-medium whitespace-nowrap transition-colors ${
                    chunkingStrategy === s
                      ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                      : 'text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100'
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
                  className="mb-1 block text-[11px] text-zinc-600 dark:text-zinc-400"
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
                  className="w-full border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums text-zinc-900 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100"
                />
              </div>
              <div>
                <label
                  htmlFor="chunk-overlap-input"
                  className="mb-1 block text-[11px] text-zinc-600 dark:text-zinc-400"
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
                  className="w-full border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums text-zinc-900 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100"
                />
              </div>
            </div>
          </div>
        </section>

        {/* Live Ingestion Pipeline Telemetry */}
        {progress && (
          <section
            aria-live="polite"
            className="border border-zinc-200 bg-zinc-50 p-4 dark:border-zinc-800 dark:bg-[#111113]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs">
                <span className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                  {progress.fileName}
                </span>
                <span className="text-zinc-400" aria-hidden="true">·</span>
                <span
                  className={
                    progress.stage === 'complete' || progress.stage === 'deduplicated'
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : progress.stage === 'error' || progress.stage === 'cancelled'
                        ? 'text-amber-600 dark:text-amber-400'
                        : 'text-zinc-700 dark:text-zinc-300'
                  }
                >
                  {progress.message}
                </span>
              </div>
              <div className="flex items-center gap-4 font-mono text-[11px] tabular-nums text-zinc-600 dark:text-zinc-400">
                <span>Chunks: {progress.chunkCount}</span>
                <span>Elapsed: {progress.elapsedMs}ms</span>
                <span>Throughput: {progress.throughputChunksPerSec} chk/s</span>
                {isIngesting && (
                  <button
                    type="button"
                    onClick={() => abortRef.current?.abort()}
                    className="inline-flex items-center gap-1 border border-red-500/40 px-2 py-0.5 text-red-600 hover:bg-red-500/10 dark:text-red-400"
                  >
                    <Square className="h-2.5 w-2.5" aria-hidden="true" />
                    Cancel
                  </button>
                )}
              </div>
            </div>

            <div className="mt-3 grid grid-cols-5 gap-1.5">
              {PIPELINE_STAGES.map((stage, idx) => {
                const done =
                  progress.stage === 'complete' ||
                  progress.stage === 'deduplicated' ||
                  activeStageIndex > idx;
                const current = progress.stage === stage.key;
                return (
                  <div
                    key={stage.key}
                    className={`border px-2.5 py-1.5 font-mono text-[11px] ${
                      done
                        ? 'border-emerald-600/50 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                        : current
                          ? 'border-zinc-500 bg-white text-zinc-950 dark:bg-[#09090B] dark:text-zinc-50'
                          : 'border-zinc-200 bg-transparent text-zinc-400 dark:border-zinc-800 dark:text-zinc-600'
                    }`}
                  >
                    {stage.label}
                  </div>
                );
              })}
            </div>
          </section>
        )}

        {ingestError && (
          <div
            role="alert"
            className="flex flex-wrap items-start justify-between gap-3 border border-red-500/40 bg-red-500/5 px-4 py-3 text-xs text-red-700 dark:text-red-300"
          >
            <div className="flex min-w-0 flex-1 items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" aria-hidden="true" />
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
                className="shrink-0 bg-zinc-900 px-3 py-1.5 text-[11px] font-medium whitespace-nowrap text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                Switch Embeddings to Gemini Native
              </button>
            )}
          </div>
        )}

        {/* Indexed Documents Table */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200">
              Indexed Corpus ({documents.length})
            </h2>
            <span className="font-mono text-[11px] text-zinc-500">
              Select a document to inspect chunk boundaries &amp; overlap regions
            </span>
          </div>

          <div className="overflow-x-auto border border-zinc-200 dark:border-zinc-800">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 bg-zinc-50 text-[11px] font-medium text-zinc-500 dark:border-zinc-800 dark:bg-[#111113]">
                  <th className="px-3.5 py-2.5">Document</th>
                  <th className="px-3 py-2.5">SHA-256 Digest</th>
                  <th className="px-3 py-2.5">Strategy</th>
                  <th className="px-3 py-2.5 text-right">Pages</th>
                  <th className="px-3 py-2.5 text-right">Chunks</th>
                  <th className="px-3 py-2.5 text-right">Tokens</th>
                  <th className="px-3.5 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-200 dark:divide-zinc-800">
                {documents.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-4 py-8 text-center text-zinc-500">
                      No documents indexed yet. Upload a PDF/MD/TXT file or click &ldquo;Ingest Sample Technical Spec&rdquo;.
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
                            ? 'bg-zinc-100/80 dark:bg-[#18181B]'
                            : 'hover:bg-zinc-50 dark:hover:bg-[#111113]'
                        }`}
                      >
                        <td className="px-3.5 py-2.5">
                          <button
                            type="button"
                            onClick={() => setSelectedDocId(doc.id)}
                            className="text-left"
                          >
                            <div className="font-medium text-zinc-900 dark:text-zinc-100">
                              {doc.title}
                            </div>
                            <div className="font-mono text-[11px] text-zinc-500">
                              {doc.fileName} · {(doc.byteSize / 1024).toFixed(1)} KB
                            </div>
                          </button>
                        </td>
                        <td className="px-3 py-2.5 font-mono text-[11px] text-zinc-600 dark:text-zinc-400">
                          <button
                            type="button"
                            onClick={() => handleCopyHash(doc.contentHash)}
                            title={doc.contentHash}
                            className="inline-flex items-center gap-1.5 hover:text-zinc-900 dark:hover:text-zinc-100"
                          >
                            <span>{doc.contentHash.slice(0, 12)}</span>
                            {copiedHash === doc.contentHash ? (
                              <Check className="h-3 w-3 text-emerald-500" aria-hidden="true" />
                            ) : (
                              <Copy className="h-3 w-3 opacity-60" aria-hidden="true" />
                            )}
                          </button>
                        </td>
                        <td className="px-3 py-2.5 font-mono text-[11px] text-zinc-700 dark:text-zinc-300">
                          {doc.chunkingStrategy} ({doc.chunkSize}/{doc.chunkOverlap})
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-zinc-700 dark:text-zinc-300">
                          {doc.pageCount}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-zinc-900 dark:text-zinc-100">
                          {doc.chunkCount}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-zinc-700 dark:text-zinc-300">
                          {doc.totalTokens.toLocaleString()}
                        </td>
                        <td className="px-3.5 py-2.5 text-right">
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={isIngesting}
                              onClick={() => handleReindexSelected(doc)}
                              title={`Re-index using ${chunkingStrategy} (${chunkSize}/${chunkOverlap})`}
                              className="inline-flex items-center gap-1 border border-zinc-300 px-2 py-1 text-[11px] font-medium whitespace-nowrap text-zinc-700 hover:bg-zinc-200/70 disabled:opacity-40 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                            >
                              <RefreshCw className="h-3 w-3" aria-hidden="true" />
                              Re-index
                            </button>
                            <button
                              type="button"
                              disabled={isIngesting}
                              onClick={() => handleDeleteDoc(doc)}
                              aria-label={`Delete document ${doc.title}`}
                              className="border border-zinc-300 p-1 text-zinc-500 hover:border-red-500/60 hover:text-red-500 disabled:opacity-40 dark:border-zinc-700"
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
        </section>

        {/* Interactive Chunk Boundary & Overlap Viewer */}
        {selectedDoc && (
          <section className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200">
                  Interactive Chunk Viewer — {selectedDoc.title}
                </h2>
                <div className="mt-0.5 font-mono text-[11px] text-zinc-500">
                  Overlap regions inherited from the preceding chunk are highlighted in amber.
                </div>
              </div>
              <input
                type="search"
                value={chunkFilter}
                onChange={(e) => setChunkFilter(e.target.value)}
                placeholder="Filter chunks by text, heading, or ID…"
                aria-label="Filter chunks"
                className="w-64 border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-900 placeholder:text-zinc-400 dark:border-zinc-700 dark:bg-[#111113] dark:text-zinc-100"
              />
            </div>

            <div className="grid grid-cols-1 border border-zinc-200 dark:border-zinc-800 lg:grid-cols-[320px_1fr]">
              {/* Chunk list */}
              <div className="max-h-[420px] divide-y divide-zinc-200 overflow-y-auto border-b border-zinc-200 bg-zinc-50/50 dark:divide-zinc-800 dark:border-zinc-800 dark:bg-[#111113] lg:border-r lg:border-b-0">
                {filteredChunks.map((chunk) => {
                  const active = chunk.id === selectedChunkId;
                  return (
                    <button
                      key={chunk.id}
                      type="button"
                      onClick={() => setSelectedChunkId(chunk.id)}
                      className={`block w-full px-3 py-2.5 text-left transition-colors ${
                        active
                          ? 'bg-white dark:bg-[#18181B]'
                          : 'hover:bg-zinc-100/70 dark:hover:bg-zinc-900/60'
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                        <span className="font-medium text-zinc-900 dark:text-zinc-100">
                          #{String(chunk.chunkIndex + 1).padStart(2, '0')} · p.{chunk.pageNumber}
                        </span>
                        <span className="text-zinc-500">{chunk.tokenCount} tok</span>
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
              <div className="flex flex-col bg-white p-5 dark:bg-[#09090B]">
                {selectedChunk ? (
                  <>
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 pb-3 dark:border-zinc-800">
                      <div>
                        <div className="font-mono text-xs font-semibold text-zinc-950 dark:text-zinc-50">
                          {selectedChunk.id}
                        </div>
                        <div className="mt-0.5 text-xs text-zinc-500">
                          {selectedChunk.sectionHeader || 'No Section Header'}
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums text-zinc-600 dark:text-zinc-400">
                        <span>Page {selectedChunk.pageNumber}</span>
                        <span aria-hidden="true">·</span>
                        <span>{selectedChunk.tokenCount} tokens</span>
                        <span aria-hidden="true">·</span>
                        <span>
                          Chars [{selectedChunk.charStart}..{selectedChunk.charEnd}]
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>Overlap {selectedChunk.overlapEnd - selectedChunk.overlapStart} chars</span>
                        <span aria-hidden="true">·</span>
                        <span>Vec {selectedChunk.embedding.length}d</span>
                      </div>
                    </div>

                    <div className="mt-4 flex-1 overflow-y-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-zinc-800 dark:text-zinc-200">
                      {selectedChunk.overlapEnd > selectedChunk.overlapStart ? (
                        <>
                          <mark className="bg-amber-500/20 px-0.5 text-amber-900 dark:text-amber-200">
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
