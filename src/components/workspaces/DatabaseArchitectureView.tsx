import React, { useEffect, useState } from 'react';
import { Database, Download, RefreshCw, Server } from 'lucide-react';
import migrationSql from '../../../supabase/migrations/001_init_rag.sql?raw';
import type { CorpusStats, DbAdapterStatus } from '../../domain/schemas';
import type { ApiKeyStatus } from '../../infrastructure/api/geminiClient';
import type { MultiProviderRouterConfig } from '../../infrastructure/llm/types';
import { CopyButton } from '../telemetry/CopyButton';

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

  const handleDownloadSql = () => {
    const blob = new Blob([migrationSql], { type: 'application/sql' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = '001_init_rag.sql';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-7xl space-y-6">
        {/* Live Connection & Storage Telemetry */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="glass-panel rounded-xl p-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0 flex-1">
                <div className="font-display flex items-center gap-2 text-xs font-semibold text-zinc-950 dark:text-zinc-50">
                  <Database className="h-4 w-4 shrink-0 text-amber-500" aria-hidden="true" />
                  Active Repository Adapter
                </div>
                <div className="mt-2 font-mono text-base font-semibold text-zinc-950 dark:text-zinc-50">
                  {dbStatus.label}
                </div>
                <div className="mt-1 break-all font-mono text-xs text-zinc-500 dark:text-zinc-400">
                  {dbStatus.endpointHint}
                </div>
              </div>
              <button
                type="button"
                onClick={handleRefresh}
                disabled={refreshing}
                className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border border-[#E6E4DD] bg-white px-3 py-1.5 text-xs font-medium whitespace-nowrap text-zinc-700 transition-colors hover:bg-zinc-50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:bg-white/[0.08]"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                Refresh Counts
              </button>
            </div>
            <div className="mt-4 border-t border-[#E6E4DD] pt-3.5 text-xs leading-relaxed text-zinc-600 dark:border-white/[0.08] dark:text-zinc-400">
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
                <div className="mt-2 font-mono text-rose-600 dark:text-rose-400">
                  Connection warning: {dbStatus.error}
                </div>
              )}
            </div>
          </div>

          <div className="glass-panel rounded-xl p-5">
            <div className="font-display flex items-center gap-2 text-xs font-semibold text-zinc-950 dark:text-zinc-50">
              <Server className="h-4 w-4 text-amber-500" aria-hidden="true" />
              Server-Side AI Runtime &amp; Hexagonal Boundaries
            </div>
            <div className="mt-4 space-y-2.5 text-xs text-zinc-600 dark:text-zinc-400">
              <div className="flex items-center justify-between font-mono">
                <span>Express API Proxy (/api/gemini/*)</span>
                <span
                  className={
                    serverHealth.ok
                      ? 'font-semibold text-emerald-600 dark:text-emerald-400'
                      : 'font-semibold text-amber-600 dark:text-amber-400'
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
                    className="cursor-pointer rounded-md border border-[#E6E4DD] bg-white px-2 py-0.5 text-[10px] font-medium text-zinc-700 hover:border-amber-500/50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-300"
                  >
                    Change
                  </button>
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 font-mono">
                <span className="shrink-0">Split Role Routing</span>
                <div className="flex items-center gap-2">
                  <span className="text-right text-[11px] text-zinc-900 dark:text-zinc-100">
                    {routerConfig.routing.embedding.modelId} · {routerConfig.routing.rerankAndJudge.modelId} · {routerConfig.routing.generation.modelId}
                  </span>
                  <button
                    type="button"
                    onClick={onOpenRouter}
                    className="cursor-pointer rounded-md border border-[#E6E4DD] bg-white px-2 py-0.5 text-[10px] font-medium text-zinc-700 hover:border-amber-500/50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-300"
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
          <h2 className="font-display mb-2.5 text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
            Live Table Row Counts
          </h2>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {[
              { table: 'documents', count: stats.documents },
              { table: 'chunks', count: stats.chunks },
              { table: 'query_traces', count: stats.queryTraces },
              { table: 'eval_datasets', count: stats.evalDatasets },
              { table: 'eval_runs', count: stats.evalRuns },
              { table: 'eval_results', count: stats.evalResults },
            ].map((item) => (
              <div key={item.table} className="glass-panel rounded-xl p-4">
                <div className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                  {item.table}
                </div>
                <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-zinc-950 dark:text-zinc-50">
                  {item.count.toLocaleString()}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Supabase Setup Instructions */}
        <section className="glass-panel rounded-xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-xs font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                Production Supabase pgvector Setup (.env.example)
              </h2>
              <p className="mt-0.5 text-xs text-zinc-600 dark:text-zinc-400">
                Execute <span className="font-mono">001_init_rag.sql</span> in the Supabase SQL Editor, then configure the variables below to automatically activate <span className="font-mono">SupabasePgVectorRepository</span>.
              </p>
            </div>
            <CopyButton
              text={ENV_SNIPPET}
              label="Copy .env Snippet"
              copiedLabel="Copied .env"
            />
          </div>
          <pre className="inset-well mt-3.5 overflow-x-auto rounded-lg p-3.5 font-mono text-xs leading-relaxed text-zinc-800 dark:text-zinc-200">
            {ENV_SNIPPET}
          </pre>
        </section>

        {/* Built-in Copyable SQL Migration Viewer */}
        <section className="glass-panel overflow-hidden rounded-xl">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E6E4DD] px-5 py-4 dark:border-white/[0.08]">
            <div>
              <div className="font-mono text-xs font-semibold text-zinc-950 dark:text-zinc-50">
                supabase/migrations/001_init_rag.sql
              </div>
              <div className="mt-0.5 text-[11px] text-zinc-500 dark:text-zinc-400">
                Tables · HNSW vector_cosine_ops index · GIN tsvector index · match_chunks_hybrid RRF RPC
              </div>
            </div>
            <div className="flex items-center gap-2">
              <CopyButton
                text={migrationSql}
                label="Copy SQL"
                copiedLabel="Copied SQL"
                variant="primary"
              />
              <button
                type="button"
                onClick={handleDownloadSql}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#E6E4DD] bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 transition-colors hover:bg-zinc-50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-200 dark:hover:bg-white/[0.08]"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Download 001_init_rag.sql
              </button>
            </div>
          </div>
          <pre className="max-h-[460px] overflow-auto bg-[#F7F6F2]/60 p-5 font-mono text-[11px] leading-relaxed text-zinc-800 dark:bg-black/40 dark:text-zinc-300">
            {migrationSql}
          </pre>
        </section>
      </div>
    </div>
  );
}
