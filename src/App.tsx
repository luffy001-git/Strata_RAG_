import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Database,
  FileStack,
  FlaskConical,
  KeyRound,
  Menu,
  Moon,
  SearchCode,
  Sun,
  Waypoints,
  X,
} from 'lucide-react';
import { ApiKeyModal } from './components/modals/ApiKeyModal';
import { DatabaseArchitectureView } from './components/workspaces/DatabaseArchitectureView';
import { CorpusInspector } from './components/workspaces/CorpusInspector';
import { EvalLab } from './components/workspaces/EvalLab';
import { ModelRouterWorkspace } from './components/workspaces/ModelRouterWorkspace';
import { QueryWorkbench } from './components/workspaces/QueryWorkbench';
import { getApiKeyStatus, type ApiKeyStatus } from './infrastructure/api/geminiClient';
import {
  getProfileById,
  loadRouterConfig,
  saveRouterConfig,
  subscribeRouterConfig,
} from './infrastructure/llm/routerService';
import type { MultiProviderRouterConfig } from './infrastructure/llm/types';
import {
  DEFAULT_STRATEGY_CONFIG,
  type CorpusStats,
  type DbAdapterStatus,
  type Document,
  type EvalDataset,
  type EvalRun,
  type RetrievalTrace,
  type StrategyConfig,
} from './domain/schemas';
import { getRagRepository } from './infrastructure/db/factory';

type WorkspaceId = 'query' | 'corpus' | 'eval' | 'router' | 'database';

const NAV_ITEMS: Array<{
  id: WorkspaceId;
  label: string;
  breadcrumb: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'query', label: 'Query & Trace', breadcrumb: 'Query & Trace Workbench', icon: SearchCode },
  { id: 'corpus', label: 'Corpus & Chunks', breadcrumb: 'Corpus & Chunk Inspector', icon: FileStack },
  { id: 'eval', label: 'Eval Lab', breadcrumb: 'Eval Lab & A/B Benchmarks', icon: FlaskConical },
  { id: 'router', label: 'Model Router', breadcrumb: 'Multi-Provider Model Router', icon: Waypoints },
  { id: 'database', label: 'Database & Schema', breadcrumb: 'Database & System Architecture', icon: Database },
];

export default function App() {
  const repository = useMemo(() => getRagRepository(), []);

  const [activeWorkspace, setActiveWorkspace] = useState<WorkspaceId>('query');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    const saved = window.localStorage.getItem('strata_theme');
    return saved ? saved === 'dark' : true;
  });

  const [strategy, setStrategy] = useState<StrategyConfig>(DEFAULT_STRATEGY_CONFIG);
  const [documents, setDocuments] = useState<Document[]>([]);
  const [traces, setTraces] = useState<RetrievalTrace[]>([]);
  const [datasets, setDatasets] = useState<EvalDataset[]>([]);
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [stats, setStats] = useState<CorpusStats>({
    documents: 0,
    chunks: 0,
    queryTraces: 0,
    evalDatasets: 0,
    evalRuns: 0,
    evalResults: 0,
  });
  const [dbStatus, setDbStatus] = useState<DbAdapterStatus>({
    kind: 'indexeddb',
    label: 'Local IndexedDB',
    connected: true,
    endpointHint: 'initializing…',
  });
  const [loadingInit, setLoadingInit] = useState(true);
  const [apiKeyModalOpen, setApiKeyModalOpen] = useState(false);
  const [apiKeyStatus, setApiKeyStatus] = useState<ApiKeyStatus>({
    mode: 'server_default',
    hasServerDefault: true,
    customKeyHint: null,
    updatedAt: null,
  });
  const [routerConfig, setRouterConfig] = useState<MultiProviderRouterConfig>(() =>
    loadRouterConfig()
  );

  useEffect(() => {
    return subscribeRouterConfig((next) => setRouterConfig(next));
  }, []);

  const handleRouterConfigChange = useCallback((next: MultiProviderRouterConfig) => {
    const saved = saveRouterConfig(next);
    setRouterConfig(saved);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add('dark');
      window.localStorage.setItem('strata_theme', 'dark');
    } else {
      root.classList.remove('dark');
      window.localStorage.setItem('strata_theme', 'light');
    }
  }, [darkMode]);

  const refreshAllState = useCallback(async () => {
    const [status, nextStats, nextDocs, nextTraces, nextDatasets, nextRuns] = await Promise.all([
      repository.getStatus(),
      repository.getStats(),
      repository.listDocuments(),
      repository.listTraces(50),
      repository.listEvalDatasets(),
      repository.listEvalRuns(),
    ]);
    setDbStatus(status);
    setStats(nextStats);
    setDocuments(nextDocs);
    setTraces(nextTraces);
    setDatasets(nextDatasets);
    setRuns(nextRuns);
  }, [repository]);

  const handleTraceRecorded = useCallback((trace: RetrievalTrace) => {
    setTraces((prev) => [trace, ...prev.filter((t) => t.id !== trace.id)].slice(0, 50));
    setStats((prev) => ({ ...prev, queryTraces: prev.queryTraces + 1 }));
  }, []);

  const handleTraceDeleted = useCallback((traceId: string) => {
    setTraces((prev) => prev.filter((t) => t.id !== traceId));
    setStats((prev) => ({ ...prev, queryTraces: Math.max(0, prev.queryTraces - 1) }));
  }, []);

  useEffect(() => {
    refreshAllState()
      .catch((err) => {
        console.error('Failed to hydrate RAG repository:', err);
      })
      .finally(() => setLoadingInit(false));

    getApiKeyStatus()
      .then((status) => setApiKeyStatus(status))
      .catch(() => {
        // Non-blocking: header remains interactive if status probe fails transiently
      });
  }, [refreshAllState]);

  const currentNav = NAV_ITEMS.find((n) => n.id === activeWorkspace) ?? NAV_ITEMS[0];
  const activeGenProfile = getProfileById(routerConfig, routerConfig.routing.generation.providerId);
  const activeRouteLabel =
    activeGenProfile.kind === 'gemini_native'
      ? `Gemini · ${routerConfig.routing.generation.modelId}`
      : `${activeGenProfile.name.split(' ')[0]} · ${routerConfig.routing.generation.modelId}`;

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-white text-zinc-950 dark:bg-[#09090B] dark:text-[#FAFAFA]">
      {/* Desktop Left-Rail Navigation */}
      <aside className="hidden w-[224px] shrink-0 flex-col border-r border-zinc-200 bg-zinc-50 dark:border-zinc-800 dark:bg-[#111113] md:flex">
        <div className="flex h-12 items-center border-b border-zinc-200 px-4 dark:border-zinc-800">
          <span className="text-sm font-bold tracking-tight whitespace-nowrap text-zinc-950 dark:text-zinc-50">
            Strata RAG
          </span>
        </div>

        <nav aria-label="Primary workspaces" className="flex-1 space-y-0.5 p-2">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeWorkspace === item.id;
            const countBadge =
              item.id === 'corpus'
                ? stats.documents
                : item.id === 'query'
                  ? stats.queryTraces
                  : item.id === 'eval'
                    ? stats.evalRuns
                    : null;

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveWorkspace(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`flex w-full items-center justify-between px-2.5 py-2 text-xs font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                    : 'text-zinc-600 hover:bg-zinc-200/70 hover:text-zinc-950 dark:text-zinc-400 dark:hover:bg-zinc-800/70 dark:hover:text-zinc-100'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  {item.label}
                </span>
                {countBadge !== null && (
                  <span
                    className={`font-mono text-[11px] tabular-nums ${
                      active ? 'opacity-80' : 'text-zinc-400 dark:text-zinc-500'
                    }`}
                  >
                    {countBadge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-zinc-200 p-3 dark:border-zinc-800">
          <div className="font-mono text-[11px] tabular-nums text-zinc-500">
            {stats.documents} docs · {stats.chunks} chunks
          </div>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div
            className="fixed inset-0 bg-black/50"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex w-64 flex-col border-r border-zinc-200 bg-white dark:border-zinc-800 dark:bg-[#111113]">
            <div className="flex h-12 items-center justify-between border-b border-zinc-200 px-4 dark:border-zinc-800">
              <span className="text-sm font-bold tracking-tight">Strata RAG</span>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="p-1 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
            <nav aria-label="Mobile workspaces" className="flex-1 space-y-0.5 p-2">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeWorkspace === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveWorkspace(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`flex w-full items-center gap-2.5 px-3 py-2.5 text-xs font-medium ${
                      active
                        ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                        : 'text-zinc-600 dark:text-zinc-400'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    {item.label}
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Column: Top Bar + Active Workspace */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <header className="flex h-12 shrink-0 items-center justify-between gap-4 border-b border-zinc-200 bg-white px-4 dark:border-zinc-800 dark:bg-[#09090B]">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="p-1.5 text-zinc-600 hover:text-zinc-950 dark:text-zinc-400 dark:hover:text-zinc-100 md:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
            <h1 className="truncate text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              {currentNav.breadcrumb}
            </h1>
          </div>

          <div className="flex shrink-0 items-center gap-2.5">
            {/* Active Multi-Provider Route Quick Jump */}
            <button
              type="button"
              onClick={() => setActiveWorkspace('router')}
              title={`Active Answer Generation Route: ${activeGenProfile.name} -> ${routerConfig.routing.generation.modelId}`}
              className={`hidden items-center gap-1.5 border px-2.5 py-1 font-mono text-[11px] whitespace-nowrap transition-colors sm:inline-flex ${
                activeGenProfile.kind === 'openai_compatible'
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-700 hover:border-emerald-500/70 dark:text-emerald-300'
                  : 'border-zinc-200 bg-zinc-50 text-zinc-700 hover:border-zinc-400 dark:border-zinc-800 dark:bg-[#111113] dark:text-zinc-300 dark:hover:border-zinc-600'
              }`}
            >
              <Waypoints className="h-3 w-3 shrink-0" aria-hidden="true" />
              <span className="max-w-[180px] truncate">{activeRouteLabel}</span>
            </button>

            {/* In-App Gemini API Key Manager Button */}
            <button
              type="button"
              onClick={() => setApiKeyModalOpen(true)}
              aria-label="Manage Gemini API Key"
              title={
                apiKeyStatus.mode === 'custom'
                  ? `Custom Gemini API key active (${apiKeyStatus.customKeyHint ?? 'custom'})`
                  : apiKeyStatus.mode === 'server_default'
                    ? 'Using server default Gemini API key — click to add or change'
                    : 'No Gemini API key configured — click to add'
              }
              className={`inline-flex items-center gap-1.5 border px-2.5 py-1 font-mono text-[11px] whitespace-nowrap transition-colors ${
                apiKeyStatus.mode === 'custom'
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-700 hover:border-emerald-500/70 dark:text-emerald-300'
                  : apiKeyStatus.mode === 'unconfigured'
                    ? 'border-amber-500/50 bg-amber-500/10 text-amber-700 hover:border-amber-500 dark:text-amber-300'
                    : 'border-zinc-200 bg-zinc-50 text-zinc-700 hover:border-zinc-400 dark:border-zinc-800 dark:bg-[#111113] dark:text-zinc-300 dark:hover:border-zinc-600'
              }`}
            >
              <KeyRound className="h-3 w-3 shrink-0" aria-hidden="true" />
              <span>
                {apiKeyStatus.mode === 'custom'
                  ? `Key · ${apiKeyStatus.customKeyHint ?? 'Custom'}`
                  : apiKeyStatus.mode === 'unconfigured'
                    ? 'Add API Key'
                    : 'API Key'}
              </span>
            </button>

            {/* Explicit Database Adapter Status Indicator */}
            <button
              type="button"
              onClick={() => setActiveWorkspace('database')}
              title={`Active storage backend: ${dbStatus.label} (${dbStatus.endpointHint})`}
              className="inline-flex items-center gap-1.5 border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] whitespace-nowrap text-zinc-700 transition-colors hover:border-zinc-400 dark:border-zinc-800 dark:bg-[#111113] dark:text-zinc-300 dark:hover:border-zinc-600"
            >
              <Database
                className={`h-3 w-3 shrink-0 ${
                  dbStatus.connected
                    ? dbStatus.kind === 'supabase_pgvector'
                      ? 'text-emerald-500'
                      : 'text-zinc-500 dark:text-zinc-400'
                    : 'text-red-500'
                }`}
                aria-hidden="true"
              />
              <span>{dbStatus.label}</span>
            </button>

            {/* Light / Dark Mode Toggle */}
            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
              className="inline-flex h-7 w-7 items-center justify-center border border-zinc-200 bg-zinc-50 text-zinc-700 transition-colors hover:bg-zinc-100 dark:border-zinc-800 dark:bg-[#111113] dark:text-zinc-300 dark:hover:bg-zinc-900"
            >
              {darkMode ? (
                <Sun className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          </div>
        </header>

        <main className="min-h-0 flex-1 overflow-hidden">
          {loadingInit ? (
            <div className="flex h-full items-center justify-center font-mono text-xs text-zinc-500">
              Initializing persistence layer…
            </div>
          ) : activeWorkspace === 'query' ? (
            <QueryWorkbench
              repository={repository}
              documents={documents}
              traces={traces}
              strategy={strategy}
              onStrategyChange={setStrategy}
              onTraceRecorded={handleTraceRecorded}
              onTraceDeleted={handleTraceDeleted}
              onCorpusChanged={refreshAllState}
              onNavigateToCorpus={() => setActiveWorkspace('corpus')}
            />
          ) : activeWorkspace === 'corpus' ? (
            <CorpusInspector
              repository={repository}
              documents={documents}
              onCorpusChanged={refreshAllState}
            />
          ) : activeWorkspace === 'eval' ? (
            <EvalLab
              repository={repository}
              documents={documents}
              datasets={datasets}
              runs={runs}
              dbStatus={dbStatus}
              onEvalStateChanged={refreshAllState}
            />
          ) : activeWorkspace === 'router' ? (
            <ModelRouterWorkspace
              config={routerConfig}
              onConfigChange={handleRouterConfigChange}
              documents={documents}
              repository={repository}
              onCorpusChanged={refreshAllState}
              geminiKeyStatus={apiKeyStatus}
              onOpenGeminiKeyModal={() => setApiKeyModalOpen(true)}
            />
          ) : (
            <DatabaseArchitectureView
              dbStatus={dbStatus}
              stats={stats}
              apiKeyStatus={apiKeyStatus}
              routerConfig={routerConfig}
              onOpenApiKeyModal={() => setApiKeyModalOpen(true)}
              onOpenRouter={() => setActiveWorkspace('router')}
              onRefresh={refreshAllState}
            />
          )}
        </main>
        <ApiKeyModal
          open={apiKeyModalOpen}
          status={apiKeyStatus}
          onClose={() => setApiKeyModalOpen(false)}
          onStatusChange={setApiKeyStatus}
        />
      </div>
    </div>
  );
}
