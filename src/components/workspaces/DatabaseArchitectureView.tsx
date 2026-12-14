import React, { useEffect, useState } from 'react';
import { Check, Copy, Database, Download, RefreshCw, Server } from 'lucide-react';
import migrationSql from '../../../supabase/migrations/001_init_rag.sql?raw';
import type { CorpusStats, DbAdapterStatus } from '../../domain/schemas';
import type { ApiKeyStatus } from '../../infrastructure/api/geminiClient';
import type { MultiProviderRouterConfig } from '../../infrastructure/llm/types';

interface DatabaseArchitectureViewProps {
  dbStatus: DbAdapterStatus;
  stats: CorpusStats;
  apiKeyStatus: ApiKeyStatus;
  routerConfig: MultiProviderRouterConfig;
  onOpenApiKeyModal: () => void;
  onOpenRouter: () => void;
  onRefresh: () => Promise<void>;
}

const ENV_SNIPPET = `# Point Strata RAG Workbench to a live Supabase PostgreSQL + pgvector database:
VITE_SUPABASE_URL="https://YOUR-PROJECT-REF.supabase.co"
VITE_SUPABASE_ANON_KEY="YOUR-SUPABASE-ANON-KEY"

# Server-side Gemini API key (configured via Settings > Secrets):
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"`;

export function DatabaseArchitectureView({
  dbStatus,
  stats,
  apiKeyStatus,
  routerConfig,
  onOpenApiKeyModal,
  onOpenRouter,
  onRefresh,
}: DatabaseArchitectureViewProps) {
  const [refreshing, setRefreshing] = useState(false);
  const [copiedSql, setCopiedSql] = useState(false);
  const [copiedEnv, setCopiedEnv] = useState(false);
  const [serverHealth, setServerHealth] = useState<{
    checked: boolean;
    ok: boolean;
    geminiConfigured: boolean;
  }>({ checked: false, ok: false, geminiConfigured: false });

  useEffect(() => {
    let active = true;
    fetch('/api/health')
      .then((res) => res.json())
      .then((data: { status?: string; geminiConfigured?: boolean }) => {
        if (!active) return;
        setServerHealth({
          checked: true,
          ok: data.status === 'ok',
          geminiConfigured: Boolean(data.geminiConfigured),
        });
      })
      .catch(() => {
        if (active) setServerHealth({ checked: true, ok: false, geminiConfigured: false });
      });
    return () => {
      active = false;
    };
  }, []);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };

  const handleCopySql = async () => {
    await navigator.clipboard.writeText(migrationSql);
    setCopiedSql(true);
    setTimeout(() => setCopiedSql(false), 1800);
  };

  const handleDownloadSql = () => {
    const blob = new Blob([migrationSql], { type: 'application/sql' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = '001_init_rag.sql';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyEnv = async () => {
    await navigator.clipboard.writeText(ENV_SNIPPET);
    setCopiedEnv(true);
    setTimeout(() => setCopiedEnv(false), 1800);
  };

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto bg-white p-6 dark:bg-[#09090B]">
      <div className="mx-auto w-full max-w-7xl space-y-6">
        {/* Live Connection & Storage Telemetry */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="border border-zinc-200 bg-zinc-50/60 p-5 dark:border-zinc-800 dark:bg-[#111113]">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                  <Database className="h-4 w-4 shrink-0 text-zinc-500" aria-hidden="true" />
                  Active Repository Adapter
                </div>
                <div className="mt-2 font-mono text-base font-semibold text-zinc-950 dark:text-zinc-50">
                  {dbStatus.label}
                </div>
                <div className="mt-1 break-all font-mono text-xs text-zinc-500">
                  {dbStatus.endpointHint}
                </div>
              </div>
              <button
                type="button"
                onClick={handleRefresh}
                disabled={refreshing}
                className="inline-flex shrink-0 items-center gap-1.5 border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium whitespace-nowrap text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-300 dark:hover:bg-zinc-900"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                Refresh Counts
              </button>
            </div>
            <div className="mt-3 border-t border-zinc-200 pt-3 text-xs text-zinc-600 dark:border-zinc-800 dark:text-zinc-400">
              {dbStatus.kind === 'supabase_pgvector' ? (
                <span>
                  Connected to PostgreSQL with <span className="font-mono">pgvector</span> HNSW and{' '}
                  <span className="font-mono">tsvector</span> GIN hybrid RRF search.
                </span>
              ) : (
                <span>
                  Supabase environment variables are not set; browser{' '}
                  <span className="font-mono">IndexedDbRepository</span> is active for durable local persistence across reloads.
                </span>
              )}
              {dbStatus.error && (
                <div className="mt-2 font-mono text-red-600 dark:text-red-400">
                  Connection warning: {dbStatus.error}
                </div>
              )}
            </div>
          </div>

          <div className="border border-zinc-200 bg-zinc-50/60 p-5 dark:border-zinc-800 dark:bg-[#111113]">
            <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
              <Server className="h-4 w-4 text-zinc-500" aria-hidden="true" />
              Server-Side AI Runtime &amp; Hexagonal Boundaries
            </div>
            <div className="mt-3 space-y-2 text-xs text-zinc-600 dark:text-zinc-400">
              <div className="flex items-center justify-between font-mono">
                <span>Express API Proxy (/api/gemini/*)</span>
                <span
                  className={
                    serverHealth.ok
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-amber-600 dark:text-amber-400'
                  }
                >
                  {serverHealth.checked ? (serverHealth.ok ? 'HEALTHY' : 'UNREACHABLE') : 'CHECKING…'}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2 font-mono">
                <span>Active Gemini API Key</span>
                <div className="flex items-center gap-2">
                  <span
                    className={
                      apiKeyStatus.mode === 'custom' ||
                      (apiKeyStatus.mode === 'server_default' && serverHealth.geminiConfigured)
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : 'text-amber-600 dark:text-amber-400'
                    }
                  >
                    {apiKeyStatus.mode === 'custom'
                      ? `CUSTOM (${apiKeyStatus.customKeyHint ?? 'active'})`
                      : serverHealth.checked
                        ? serverHealth.geminiConfigured
                          ? 'SERVER DEFAULT'
                          : 'NOT CONFIGURED'
                        : 'CHECKING…'}
                  </span>
                  <button
                    type="button"
                    onClick={onOpenApiKeyModal}
                    className="border border-zinc-300 bg-white px-1.5 py-0.5 text-[10px] text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-300 dark:hover:bg-zinc-900"
                  >
                    Change
                  </button>
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 font-mono">
                <span className="shrink-0">Split Role Routing</span>
                <div className="flex items-center gap-2">
                  <span className="text-right text-[11px] text-zinc-900 dark:text-zinc-100">
                    {routerConfig.routing.embedding.modelId} · {routerConfig.routing.rerankAndJudge.modelId} · {routerConfig.routing.generation.modelId}
                  </span>
                  <button
                    type="button"
                    onClick={onOpenRouter}
                    className="border border-zinc-300 bg-white px-1.5 py-0.5 text-[10px] text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-300 dark:hover:bg-zinc-900"
                  >
                    Router
                  </button>
                </div>
              </div>
              <div className="flex items-center justify-between font-mono">
                <span>Fusion &amp; Grounding</span>
                <span className="text-zinc-900 dark:text-zinc-100">
                  Dense + Okapi BM25 · RRF (k=60)
                </span>
              </div>
            </div>
          </div>
        </section>

        {/* Live Persisted Row Counts */}
        <section aria-label="Database table row counts">
          <h2 className="mb-2 text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200">
            Live Table Row Counts
          </h2>
          <div className="grid grid-cols-2 gap-px border border-zinc-200 bg-zinc-200 dark:border-zinc-800 dark:bg-zinc-800 sm:grid-cols-3 lg:grid-cols-6">
            {[
              { table: 'documents', count: stats.documents },
              { table: 'chunks', count: stats.chunks },
              { table: 'query_traces', count: stats.queryTraces },
              { table: 'eval_datasets', count: stats.evalDatasets },
              { table: 'eval_runs', count: stats.evalRuns },
              { table: 'eval_results', count: stats.evalResults },
            ].map((item) => (
              <div key={item.table} className="bg-white p-3.5 dark:bg-[#09090B]">
                <div className="font-mono text-[11px] text-zinc-500">{item.table}</div>
                <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-zinc-950 dark:text-zinc-50">
                  {item.count.toLocaleString()}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* 2-Minute Supabase Setup Instructions */}
        <section className="border border-zinc-200 bg-zinc-50/60 p-5 dark:border-zinc-800 dark:bg-[#111113]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                Production Supabase pgvector Setup (.env.example)
              </h2>
              <p className="mt-0.5 text-xs text-zinc-600 dark:text-zinc-400">
                Execute <span className="font-mono">001_init_rag.sql</span> in the Supabase SQL Editor, then configure the variables below to automatically activate <span className="font-mono">SupabasePgVectorRepository</span>.
              </p>
            </div>
            <button
              type="button"
              onClick={handleCopyEnv}
              className="inline-flex items-center gap-1.5 border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-300 dark:hover:bg-zinc-900"
            >
              {copiedEnv ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                  Copied .env
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  Copy .env Snippet
                </>
              )}
            </button>
          </div>
          <pre className="mt-3 overflow-x-auto border border-zinc-200 bg-white p-3 font-mono text-xs text-zinc-800 dark:border-zinc-800 dark:bg-[#09090B] dark:text-zinc-200">
            {ENV_SNIPPET}
          </pre>
        </section>

        {/* Built-in Copyable SQL Migration Viewer */}
        <section className="border border-zinc-200 dark:border-zinc-800">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-[#111113]">
            <div>
              <div className="font-mono text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                supabase/migrations/001_init_rag.sql
              </div>
              <div className="text-[11px] text-zinc-500">
                Tables · HNSW vector_cosine_ops index · GIN tsvector index · match_chunks_hybrid RRF RPC
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleCopySql}
                className="inline-flex items-center gap-1.5 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                {copiedSql ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                    Copied SQL
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    Copy SQL
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={handleDownloadSql}
                className="inline-flex items-center gap-1.5 border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-200 dark:hover:bg-zinc-900"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Download 001_init_rag.sql
              </button>
            </div>
          </div>
          <pre className="max-h-[460px] overflow-auto bg-white p-4 font-mono text-[11px] leading-relaxed text-zinc-800 dark:bg-[#09090B] dark:text-zinc-300">
            {migrationSql}
          </pre>
        </section>
      </div>
    </div>
  );
}
