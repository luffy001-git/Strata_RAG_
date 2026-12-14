import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Database,
  FileStack,
  FlaskConical,
  KeyRound,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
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
  const [navCollapsed, setNavCollapsed] = useState(false);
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

  // Global Esc shortcut for mobile drawer
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && mobileNavOpen) {
        setMobileNavOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileNavOpen]);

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
    <div className="studio-canvas flex h-screen w-screen overflow-hidden text-[#18181B] dark:text-[#F4F4F6]">
      {/* Desktop Left-Rail Navigation (Collapsible Frosted Glass) */}
      <aside
        className={`glass-rail hidden shrink-0 flex-col border-r border-[#E6E4DD] transition-[width] duration-200 ease-out dark:border-white/[0.08] md:flex ${
          navCollapsed ? 'w-[62px]' : 'w-[228px]'
        }`}
      >
        <div
          className={`flex h-13 items-center border-b border-[#E6E4DD] dark:border-white/[0.08] ${
            navCollapsed ? 'justify-center px-2' : 'justify-between px-4'
          }`}
        >
          {!navCollapsed && (
            <span className="font-display text-[15px] font-bold tracking-tight whitespace-nowrap text-zinc-950 dark:text-zinc-50">
              Strata
            </span>
          )}
          <button
            type="button"
            onClick={() => setNavCollapsed((c) => !c)}
            aria-label={navCollapsed ? 'Expand navigation sidebar' : 'Collapse navigation sidebar'}
            title={navCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg text-zinc-500 transition-colors hover:bg-zinc-200/60 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100"
          >
            {navCollapsed ? (
              <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
            ) : (
              <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </div>

        <nav aria-label="Primary workspaces" className="flex-1 space-y-1 p-2.5">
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
                title={navCollapsed ? item.label : undefined}
                className={`group flex w-full cursor-pointer items-center rounded-lg text-xs font-medium whitespace-nowrap transition-all duration-150 ${
                  navCollapsed ? 'justify-center p-2.5' : 'justify-between px-3 py-2'
                } ${
                  active
                    ? 'border border-amber-500/35 bg-amber-500/12 text-amber-800 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.12)] dark:border-amber-400/30 dark:bg-amber-500/14 dark:text-amber-300'
                    : 'border border-transparent text-zinc-600 hover:bg-zinc-200/60 hover:text-zinc-950 dark:text-zinc-400 dark:hover:bg-white/[0.05] dark:hover:text-zinc-100'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon
                    className={`h-4 w-4 shrink-0 transition-colors ${
                      active
                        ? 'text-amber-600 dark:text-amber-400'
                        : 'text-zinc-500 group-hover:text-zinc-800 dark:text-zinc-500 dark:group-hover:text-zinc-200'
                    }`}
                    aria-hidden="true"
                  />
                  {!navCollapsed && <span>{item.label}</span>}
                </span>
                {!navCollapsed && countBadge !== null && (
                  <span
                    className={`font-mono text-[11px] tabular-nums ${
                      active
                        ? 'text-amber-700 dark:text-amber-300'
                        : 'text-zinc-400 dark:text-zinc-500'
                    }`}
                  >
                    {countBadge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-[#E6E4DD] p-3.5 dark:border-white/[0.08]">
          {navCollapsed ? (
            <div
              className="text-center font-mono text-[10px] tabular-nums text-zinc-500"
              title={`${stats.documents} documents · ${stats.chunks} chunks`}
            >
              {stats.documents}d
            </div>
          ) : (
            <div className="flex items-center justify-between font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
              <span>{stats.documents} docs</span>
              <span aria-hidden="true">·</span>
              <span>{stats.chunks.toLocaleString()} chunks</span>
            </div>
          )}
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div
            className="fixed inset-0 bg-black/60 backdrop-blur-xs"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex w-64 flex-col border-r border-[#E6E4DD] bg-white dark:border-white/[0.08] dark:bg-[#121216]">
            <div className="flex h-13 items-center justify-between border-b border-[#E6E4DD] px-4 dark:border-white/[0.08]">
              <span className="font-display text-[15px] font-bold tracking-tight">Strata</span>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
            <nav aria-label="Mobile workspaces" className="flex-1 space-y-1 p-2.5">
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
                    className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2.5 text-xs font-medium ${
                      active
                        ? 'border border-amber-500/35 bg-amber-500/12 text-amber-800 dark:text-amber-300'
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
        <header className="glass-rail flex h-13 shrink-0 items-center justify-between gap-4 border-b border-[#E6E4DD] px-5 dark:border-white/[0.08]">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-lg p-1.5 text-zinc-600 hover:bg-zinc-200/60 hover:text-zinc-950 dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100 md:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
            <div className="flex min-w-0 items-center gap-2 text-xs">
              <span className="hidden text-zinc-400 dark:text-zinc-500 sm:inline">Workspace</span>
              <span className="hidden text-zinc-300 dark:text-zinc-700 sm:inline" aria-hidden="true">
                /
              </span>
              <h1 className="font-display truncate text-[13px] font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
                {currentNav.breadcrumb}
              </h1>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {/* Active Storage Backend Jump */}
            <button
              type="button"
              onClick={() => setActiveWorkspace('database')}
              title={`Active storage backend: ${dbStatus.label} (${dbStatus.endpointHint})`}
              className="hidden cursor-pointer items-center gap-1.5 rounded-lg border border-[#E6E4DD] bg-white px-2.5 py-1.5 font-mono text-[11px] whitespace-nowrap text-zinc-700 transition-colors hover:border-zinc-300 hover:bg-zinc-50 dark:border-white/[0.08] dark:bg-white/[0.03] dark:text-zinc-300 dark:hover:border-white/[0.16] dark:hover:bg-white/[0.06] lg:inline-flex"
            >
              <Database
                className={`h-3.5 w-3.5 shrink-0 ${
                  dbStatus.connected
                    ? dbStatus.kind === 'supabase_pgvector'
                      ? 'text-emerald-500'
                      : 'text-zinc-500 dark:text-zinc-400'
                    : 'text-rose-500'
                }`}
                aria-hidden="true"
              />
              <span>{dbStatus.label}</span>
            </button>

            {/* Unified Router & API Keys Slide-Over Drawer Trigger */}
            <button
              type="button"
              onClick={() => setApiKeyModalOpen(true)}
              aria-label="Open Router and API Keys drawer"
              title={`Active Route: ${activeGenProfile.name} (${routerConfig.routing.generation.modelId}) · Click to manage API keys & routing`}
              className={`inline-flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 font-mono text-[11px] whitespace-nowrap transition-all duration-150 ${
                apiKeyStatus.mode === 'unconfigured'
                  ? 'border-amber-500/50 bg-amber-500/12 text-amber-800 hover:bg-amber-500/20 dark:text-amber-300'
                  : activeGenProfile.kind === 'openai_compatible'
                    ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-800 hover:border-emerald-500/60 dark:text-emerald-300'
                    : 'border-[#E6E4DD] bg-white text-zinc-800 hover:border-amber-500/50 dark:border-white/[0.09] dark:bg-white/[0.04] dark:text-zinc-200 dark:hover:border-amber-500/40 dark:hover:bg-white/[0.07]'
              }`}
            >
              <KeyRound className="h-3.5 w-3.5 shrink-0 text-amber-500" aria-hidden="true" />
              <span className="hidden max-w-[270px] truncate sm:inline">{activeRouteLabel}</span>
              <span className="sm:hidden">Keys</span>
            </button>

            {/* Light / Dark Mode Toggle */}
            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
              title={darkMode ? 'Switch to Warm Editorial Light Mode' : 'Switch to Tactile Obsidian Dark Mode'}
              className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border border-[#E6E4DD] bg-white text-zinc-700 transition-colors hover:border-amber-500/50 hover:text-amber-600 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-amber-500/40 dark:hover:text-amber-400"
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
              onNavigateToRouter={() => setActiveWorkspace('router')}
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
          routerConfig={routerConfig}
          onOpenFullRouter={() => setActiveWorkspace('router')}
          onClose={() => setApiKeyModalOpen(false)}
          onStatusChange={setApiKeyStatus}
        />
      </div>
    </div>
  );
}
