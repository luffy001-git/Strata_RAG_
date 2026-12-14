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
    if (typeof window === 'undefined') return false;
    const saved = window.localStorage.getItem('strata_studio_theme');
    return saved === 'dark';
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
      window.localStorage.setItem('strata_studio_theme', 'dark');
    } else {
      root.classList.remove('dark');
      window.localStorage.setItem('strata_studio_theme', 'light');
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
    <div className="studio-canvas flex h-screen w-screen overflow-hidden text-[#1C1917] dark:text-[#F4F4F6]">
      {/* Desktop Left-Rail Navigation with Unbroken h-14 Header */}
      <aside
        className={`studio-rail hidden shrink-0 flex-col border-r border-[#E7E5E4] transition-[width] duration-200 ease-out dark:border-white/[0.08] md:flex ${
          navCollapsed ? 'w-[64px]' : 'w-[228px]'
        }`}
      >
        <div
          className={`flex h-14 shrink-0 items-center border-b border-[#E7E5E4] dark:border-white/[0.08] ${
            navCollapsed ? 'justify-center px-2' : 'justify-between px-4'
          }`}
        >
          {!navCollapsed && (
            <span className="font-display text-[15px] font-bold tracking-tight whitespace-nowrap text-[#1C1917] dark:text-zinc-50">
              Strata
            </span>
          )}
          <button
            type="button"
            onClick={() => setNavCollapsed((c) => !c)}
            aria-label={navCollapsed ? 'Expand navigation sidebar' : 'Collapse navigation sidebar'}
            title={navCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[#57534E] transition-colors hover:bg-[#F4F2ED] hover:text-[#1C1917] dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100"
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
                className={`group flex h-9 w-full cursor-pointer items-center rounded-lg text-xs font-medium whitespace-nowrap transition-all duration-150 ${
                  navCollapsed ? 'justify-center px-2' : 'justify-between px-3'
                } ${
                  active
                    ? 'border border-[#C7D2FE] bg-[#EEF2FF] text-[#4338CA] dark:border-indigo-400/35 dark:bg-indigo-500/15 dark:text-indigo-200'
                    : 'border border-transparent text-[#57534E] hover:bg-[#F4F2ED] hover:text-[#1C1917] dark:text-zinc-400 dark:hover:bg-white/[0.05] dark:hover:text-zinc-100'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon
                    className={`h-4 w-4 shrink-0 transition-colors ${
                      active
                        ? 'text-[#6366F1] dark:text-indigo-300'
                        : 'text-[#78716C] group-hover:text-[#1C1917] dark:text-zinc-500 dark:group-hover:text-zinc-200'
                    }`}
                    aria-hidden="true"
                  />
                  {!navCollapsed && <span>{item.label}</span>}
                </span>
                {!navCollapsed && countBadge !== null && (
                  <span
                    className={`font-mono text-[11px] tabular-nums ${
                      active
                        ? 'font-semibold text-[#4338CA] dark:text-indigo-200'
                        : 'text-[#78716C] dark:text-zinc-500'
                    }`}
                  >
                    {countBadge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-[#E7E5E4] p-3.5 dark:border-white/[0.08]">
          {navCollapsed ? (
            <div
              className="text-center font-mono text-[10px] tabular-nums text-[#57534E] dark:text-zinc-400"
              title={`${stats.documents} documents · ${stats.chunks} chunks`}
            >
              {stats.documents}d
            </div>
          ) : (
            <div className="flex items-center justify-between font-mono text-[11px] tabular-nums text-[#57534E] dark:text-zinc-400">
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
            className="fixed inset-0 bg-[#1C1917]/35 backdrop-blur-[2px]"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex w-64 flex-col border-r border-[#E7E5E4] bg-white dark:border-white/[0.08] dark:bg-[#14141A]">
            <div className="flex h-14 items-center justify-between border-b border-[#E7E5E4] px-4 dark:border-white/[0.08]">
              <span className="font-display text-[15px] font-bold tracking-tight">Strata</span>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[#57534E] hover:bg-[#F4F2ED] hover:text-[#1C1917] dark:hover:bg-white/[0.06] dark:hover:text-zinc-100"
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
                    className={`flex h-9 w-full items-center gap-2.5 rounded-lg px-3 text-xs font-medium ${
                      active
                        ? 'border border-[#C7D2FE] bg-[#EEF2FF] text-[#4338CA] dark:border-indigo-400/35 dark:bg-indigo-500/15 dark:text-indigo-200'
                        : 'text-[#57534E] dark:text-zinc-400'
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

      {/* Main Column: Unbroken h-14 Top Bar + Active Workspace */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <header className="studio-rail flex h-14 shrink-0 items-center justify-between gap-4 border-b border-[#E7E5E4] px-5 dark:border-white/[0.08]">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[#57534E] hover:bg-[#F4F2ED] hover:text-[#1C1917] dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100 md:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
            <div className="flex min-w-0 items-center gap-2 text-xs">
              <span className="hidden text-[#78716C] dark:text-zinc-500 sm:inline">Workspace</span>
              <span className="hidden text-[#D6D3D1] dark:text-zinc-700 sm:inline" aria-hidden="true">
                /
              </span>
              <h1 className="font-display truncate text-sm font-semibold tracking-tight text-[#1C1917] dark:text-zinc-50">
                {currentNav.breadcrumb}
              </h1>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {/* Active Storage Backend Button (Standardized h-9 px-3.5 rounded-lg) */}
            <button
              type="button"
              onClick={() => setActiveWorkspace('database')}
              title={`Active storage backend: ${dbStatus.label} (${dbStatus.endpointHint})`}
              className="hidden h-9 cursor-pointer items-center justify-center gap-2 rounded-lg border border-[#E7E5E4] bg-white px-3.5 text-xs font-medium whitespace-nowrap text-[#1C1917] shadow-[0_1px_2px_rgba(28,25,23,0.03)] transition-colors hover:border-[#C7D2FE] hover:bg-[#EEF2FF]/60 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-200 dark:hover:border-indigo-400/40 lg:inline-flex"
            >
              <Database
                className={`h-3.5 w-3.5 shrink-0 ${
                  dbStatus.connected
                    ? dbStatus.kind === 'supabase_pgvector'
                      ? 'text-[#10B981]'
                      : 'text-[#6366F1]'
                    : 'text-[#F43F5E]'
                }`}
                aria-hidden="true"
              />
              <span className="font-mono text-[11px]">{dbStatus.label}</span>
            </button>

            {/* Unified Router & API Keys Slide-Over Drawer Trigger (Standardized h-9 px-3.5 rounded-lg) */}
            <button
              type="button"
              onClick={() => setApiKeyModalOpen(true)}
              aria-label="Open Router and API Keys drawer"
              title={`Active Route: ${activeGenProfile.name} (${routerConfig.routing.generation.modelId}) · Click to manage API keys & routing`}
              className={`inline-flex h-9 cursor-pointer items-center justify-center gap-2 rounded-lg border px-3.5 text-xs font-medium whitespace-nowrap shadow-[0_1px_2px_rgba(28,25,23,0.03)] transition-all duration-150 ${
                apiKeyStatus.mode === 'unconfigured'
                  ? 'border-[#FED7AA] bg-[#FFF7ED] text-[#C2410C] hover:border-[#F97316] dark:border-orange-400/40 dark:bg-orange-500/12 dark:text-orange-300'
                  : activeGenProfile.kind === 'openai_compatible'
                    ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#047857] hover:border-[#10B981] dark:border-emerald-500/35 dark:bg-emerald-500/10 dark:text-emerald-300'
                    : 'border-[#C7D2FE] bg-[#EEF2FF] text-[#4338CA] hover:border-[#6366F1] dark:border-indigo-400/35 dark:bg-indigo-500/12 dark:text-indigo-200'
              }`}
            >
              <KeyRound className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="hidden max-w-[270px] truncate font-mono text-[11px] sm:inline">
                {activeRouteLabel}
              </span>
              <span className="sm:hidden">Keys</span>
            </button>

            {/* Light / Dark Mode Toggle (Standardized h-9 w-9 rounded-lg) */}
            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
              title={darkMode ? 'Switch to Editorial Pastel Light Mode' : 'Switch to Dark Mode'}
              className="inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg border border-[#E7E5E4] bg-white text-[#57534E] shadow-[0_1px_2px_rgba(28,25,23,0.03)] transition-colors hover:border-[#C7D2FE] hover:bg-[#EEF2FF]/60 hover:text-[#4338CA] dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-indigo-400/40 dark:hover:text-indigo-300"
            >
              {darkMode ? (
                <Sun className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Moon className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          </div>
        </header>

        <main className="min-h-0 flex-1 overflow-hidden">
          {loadingInit ? (
            <div className="flex h-full items-center justify-center font-mono text-xs text-[#57534E] dark:text-zinc-400">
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
              onNavigateToEval={() => setActiveWorkspace('eval')}
              onNavigateToDatabase={() => setActiveWorkspace('database')}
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
