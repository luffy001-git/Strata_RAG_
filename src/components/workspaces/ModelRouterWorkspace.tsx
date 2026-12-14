import React, { useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Layers,
  Loader2,
  Lock,
  Plus,
  RefreshCw,
  Search,
  Server,
  ShieldCheck,
  Trash2,
  Waypoints,
} from 'lucide-react';
import { reindexDocumentPipeline } from '../../core/ingestion/pipeline';
import type { Document } from '../../domain/schemas';
import type { ApiKeyStatus } from '../../infrastructure/api/geminiClient';
import type { IRagRepository } from '../../infrastructure/db/repository';
import { checkEmbeddingCompatibility } from '../../infrastructure/llm/dimensionLock';
import {
  fetchLiveModels,
  testRouterConnection,
} from '../../infrastructure/llm/openaiCompatibleClient';
import {
  AUTO_ROUTER_MODEL_ENTRY,
  BUILTIN_PROVIDER_PRESETS,
  GEMINI_NATIVE_CATALOG,
  GEMINI_NATIVE_MODELS,
  GEMINI_NATIVE_PROFILE_ID,
} from '../../infrastructure/llm/presets';
import {
  getProviderApiKey,
  lockEmbeddingSpace,
  setProviderApiKey,
} from '../../infrastructure/llm/routerService';
import type {
  ModelCatalogEntry,
  ModelExecutionStatus,
  MultiProviderRouterConfig,
  PipelineRole,
  ProviderPresetId,
  ProviderProfile,
  RouterHealthProbeResult,
} from '../../infrastructure/llm/types';
import { isLocalhostUrl, normalizeBaseUrl } from '../../infrastructure/llm/urlUtils';

interface ModelRouterWorkspaceProps {
  config: MultiProviderRouterConfig;
  onConfigChange: (next: MultiProviderRouterConfig) => void;
  documents: Document[];
  repository: IRagRepository;
  onCorpusChanged: () => Promise<void>;
  geminiKeyStatus: ApiKeyStatus;
  onOpenGeminiKeyModal: () => void;
}

const PRESET_ORDER: Array<{
  id: ProviderPresetId;
  shortLabel: string;
  hint: string;
}> = [
  {
    id: 'freellmapi_local',
    shortLabel: 'FreeLLMAPI Local Server',
    hint: 'http://localhost:3001/v1',
  },
  {
    id: 'freellmapi_desktop',
    shortLabel: 'FreeLLMAPI Desktop App',
    hint: 'http://127.0.0.1:31415/v1',
  },
  {
    id: 'custom_openai',
    shortLabel: 'Custom OpenAI Router',
    hint: 'HTTPS · OpenRouter / LiteLLM / Tunnel',
  },
  {
    id: 'gemini_native',
    shortLabel: 'Google Gemini Native',
    hint: '@google/genai co-provider',
  },
];

function ExecutionStatusBadge({ status }: { status?: ModelExecutionStatus }) {
  if (!status) return null;
  if (status === 'ready') {
    return (
      <span className="inline-flex items-center border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
        ready
      </span>
    );
  }
  if (status === 'exhausted') {
    return (
      <span className="inline-flex items-center border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-amber-700 dark:text-amber-300">
        exhausted
      </span>
    );
  }
  return (
    <span className="inline-flex items-center border border-red-500/40 bg-red-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-red-700 dark:text-red-300">
      needsKey
    </span>
  );
}

export function ModelRouterWorkspace({
  config,
  onConfigChange,
  documents,
  repository,
  onCorpusChanged,
  geminiKeyStatus,
  onOpenGeminiKeyModal,
}: ModelRouterWorkspaceProps) {
  const [selectedProfileId, setSelectedProfileId] = useState<string>(config.activeProfileId);
  const [showApiKey, setShowApiKey] = useState(false);
  const [apiKeyDrafts, setApiKeyDrafts] = useState<Record<string, string>>(() => {
    const initial: Record<string, string> = {};
    for (const p of config.profiles) {
      initial[p.id] = getProviderApiKey(p.id);
    }
    return initial;
  });

  // Live model catalog cache per profile ID
  const [catalogByProfile, setCatalogByProfile] = useState<Record<string, ModelCatalogEntry[]>>(
    () => ({
      [GEMINI_NATIVE_PROFILE_ID]: GEMINI_NATIVE_CATALOG,
    })
  );
  const [catalogSearch, setCatalogSearch] = useState('');
  const [fetchingModels, setFetchingModels] = useState(false);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [lastCatalogMeta, setLastCatalogMeta] = useState<{
    profileId: string;
    httpStatus: number;
    latencyMs: number;
    routedVia: string | null;
    count: number;
  } | null>(null);

  // Real connectivity & health probe state
  const [testingRouter, setTestingRouter] = useState(false);
  const [probeResult, setProbeResult] = useState<RouterHealthProbeResult | null>(null);

  // Re-index corpus under new embedding model state
  const [reindexingEmbeddings, setReindexingEmbeddings] = useState(false);
  const [reindexStatusMsg, setReindexStatusMsg] = useState<string | null>(null);
  const [reindexError, setReindexError] = useState<string | null>(null);

  const probeAbortRef = useRef<AbortController | null>(null);

  const selectedProfile = useMemo(
    () =>
      config.profiles.find((p) => p.id === selectedProfileId) ??
      config.profiles[0] ??
      BUILTIN_PROVIDER_PRESETS.freellmapi_local,
    [config.profiles, selectedProfileId]
  );

  const normalizedUrlPreview = useMemo(() => {
    if (selectedProfile.kind === 'gemini_native') return '/api/gemini/* (server-side proxy)';
    if (selectedProfile.useViteProxy) return '/router-proxy/v1 (Vite local proxy)';
    try {
      return normalizeBaseUrl(selectedProfile.baseUrl) || 'Enter base URL…';
    } catch (err) {
      return err instanceof Error ? err.message : 'Invalid URL';
    }
  }, [selectedProfile]);

  const activeCatalog: ModelCatalogEntry[] = useMemo(() => {
    if (selectedProfile.kind === 'gemini_native') {
      return GEMINI_NATIVE_CATALOG;
    }
    const fetched = catalogByProfile[selectedProfile.id];
    if (fetched && fetched.length > 0) return fetched;
    return [AUTO_ROUTER_MODEL_ENTRY];
  }, [selectedProfile, catalogByProfile]);

  const filteredCatalog = useMemo(() => {
    const q = catalogSearch.trim().toLowerCase();
    if (!q) return activeCatalog;
    return activeCatalog.filter(
      (m) =>
        m.id.toLowerCase().includes(q) ||
        m.label.toLowerCase().includes(q) ||
        (m.ownedBy?.toLowerCase().includes(q) ?? false) ||
        (m.executionStatus?.toLowerCase().includes(q) ?? false)
    );
  }, [activeCatalog, catalogSearch]);

  const embeddingCompat = useMemo(
    () => checkEmbeddingCompatibility(config.embeddingLock, config.routing.embedding),
    [config.embeddingLock, config.routing.embedding]
  );

  const updateProfile = (profileId: string, updater: (p: ProviderProfile) => ProviderProfile) => {
    const nextProfiles = config.profiles.map((p) => (p.id === profileId ? updater(p) : p));
    onConfigChange({
      ...config,
      activeProfileId: profileId,
      profiles: nextProfiles,
    });
  };

  const handleSelectPreset = (presetId: ProviderPresetId) => {
    const existing = config.profiles.find((p) => p.presetId === presetId);
    if (existing) {
      setSelectedProfileId(existing.id);
      onConfigChange({ ...config, activeProfileId: existing.id });
    } else {
      const created = { ...BUILTIN_PROVIDER_PRESETS[presetId] };
      onConfigChange({
        ...config,
        activeProfileId: created.id,
        profiles: [...config.profiles, created],
      });
      setSelectedProfileId(created.id);
    }
    setFetchError(null);
    setProbeResult(null);
  };

  const handleApiKeyInput = (profileId: string, value: string) => {
    setApiKeyDrafts((prev) => ({ ...prev, [profileId]: value }));
    setProviderApiKey(profileId, value);
  };

  const handleAddCustomHeader = () => {
    updateProfile(selectedProfile.id, (p) => ({
      ...p,
      customHeaders: [...p.customHeaders, { key: 'X-Title', value: 'Strata RAG Workbench' }],
    }));
  };

  const handleUpdateCustomHeader = (index: number, field: 'key' | 'value', val: string) => {
    updateProfile(selectedProfile.id, (p) => ({
      ...p,
      customHeaders: p.customHeaders.map((h, i) => (i === index ? { ...h, [field]: val } : h)),
    }));
  };

  const handleRemoveCustomHeader = (index: number) => {
    updateProfile(selectedProfile.id, (p) => ({
      ...p,
      customHeaders: p.customHeaders.filter((_, i) => i !== index),
    }));
  };

  const handleFetchLiveModels = async () => {
    if (selectedProfile.kind === 'gemini_native') {
      setCatalogByProfile((prev) => ({
        ...prev,
        [GEMINI_NATIVE_PROFILE_ID]: GEMINI_NATIVE_CATALOG,
      }));
      setLastCatalogMeta({
        profileId: GEMINI_NATIVE_PROFILE_ID,
        httpStatus: 200,
        latencyMs: 1,
        routedVia: 'google-genai',
        count: GEMINI_NATIVE_CATALOG.length,
      });
      return;
    }

    probeAbortRef.current?.abort();
    const controller = new AbortController();
    probeAbortRef.current = controller;

    setFetchingModels(true);
    setFetchError(null);
    try {
      const apiKey = apiKeyDrafts[selectedProfile.id] ?? getProviderApiKey(selectedProfile.id);
      const res = await fetchLiveModels(selectedProfile, apiKey, controller.signal);
      setCatalogByProfile((prev) => ({
        ...prev,
        [selectedProfile.id]: res.models,
      }));
      setLastCatalogMeta({
        profileId: selectedProfile.id,
        httpStatus: res.httpStatus,
        latencyMs: res.latencyMs,
        routedVia: res.routedVia,
        count: res.models.length,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setFetchError(err instanceof Error ? err.message : 'Failed to fetch live models.');
    } finally {
      setFetchingModels(false);
    }
  };

  const handleTestConnection = async () => {
    if (selectedProfile.kind === 'gemini_native') {
      setTestingRouter(true);
      setProbeResult(null);
      const t0 = performance.now();
      try {
        const res = await fetch('/api/health');
        const data = (await res.json()) as { status?: string; geminiConfigured?: boolean };
        const ms = Math.max(1, Math.round(performance.now() - t0));
        setProbeResult({
          ok: res.ok && Boolean(data.geminiConfigured),
          checkedAt: new Date().toISOString(),
          normalizedBaseUrl: '/api/gemini',
          effectiveEndpoint: '/api/health',
          modelsHttpStatus: res.status,
          chatHttpStatus: res.ok && data.geminiConfigured ? 200 : null,
          modelsLatencyMs: ms,
          chatLatencyMs: ms,
          totalLatencyMs: ms,
          discoveredModelCount: GEMINI_NATIVE_CATALOG.length,
          routedVia: 'google-genai',
          resolvedModel: GEMINI_NATIVE_MODELS.generation,
          errorMessage: data.geminiConfigured
            ? null
            : 'No Gemini API key configured. Click "API Key" in the top bar to add one.',
          diagnosticKind: data.geminiConfigured ? 'none' : 'auth',
          diagnosticAction: data.geminiConfigured
            ? null
            : 'Open the Gemini API Key modal to verify and save a key.',
        });
      } finally {
        setTestingRouter(false);
      }
      return;
    }

    probeAbortRef.current?.abort();
    const controller = new AbortController();
    probeAbortRef.current = controller;

    setTestingRouter(true);
    setProbeResult(null);
    setFetchError(null);
    try {
      const apiKey = apiKeyDrafts[selectedProfile.id] ?? getProviderApiKey(selectedProfile.id);
      const result = await testRouterConnection(selectedProfile, apiKey, controller.signal);
      setProbeResult(result);

      // If /models succeeded, also refresh the live catalog automatically
      if (result.modelsHttpStatus === 200) {
        try {
          const catalogRes = await fetchLiveModels(selectedProfile, apiKey, controller.signal);
          setCatalogByProfile((prev) => ({
            ...prev,
            [selectedProfile.id]: catalogRes.models,
          }));
          setLastCatalogMeta({
            profileId: selectedProfile.id,
            httpStatus: catalogRes.httpStatus,
            latencyMs: catalogRes.latencyMs,
            routedVia: catalogRes.routedVia ?? result.routedVia,
            count: catalogRes.models.length,
          });
        } catch {
          // non-fatal
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setFetchError(err instanceof Error ? err.message : 'Connectivity probe failed.');
    } finally {
      setTestingRouter(false);
    }
  };

  const assignRole = (role: PipelineRole, providerId: string, modelId: string) => {
    onConfigChange({
      ...config,
      routing: {
        ...config.routing,
        [role]: { providerId, modelId },
      },
    });
  };

  const getModelsForProvider = (providerId: string, role: PipelineRole): ModelCatalogEntry[] => {
    const provider = config.profiles.find((p) => p.id === providerId);
    if (!provider || provider.kind === 'gemini_native') {
      if (role === 'embedding') {
        return GEMINI_NATIVE_CATALOG.filter((m) => m.id === GEMINI_NATIVE_MODELS.embedding);
      }
      if (role === 'rerankAndJudge') {
        return GEMINI_NATIVE_CATALOG.filter((m) => m.id !== GEMINI_NATIVE_MODELS.embedding);
      }
      return GEMINI_NATIVE_CATALOG.filter((m) => m.id === GEMINI_NATIVE_MODELS.generation);
    }
    const cached = catalogByProfile[providerId];
    if (cached && cached.length > 0) {
      return cached;
    }
    if (role === 'embedding') {
      const emb = provider.defaultEmbeddingModel || 'text-embedding-3-small';
      return [
        {
          id: emb,
          label: `${emb} (Router /v1/embeddings)`,
          isAuto: false,
          supportsEmbeddings: true,
        },
      ];
    }
    return [AUTO_ROUTER_MODEL_ENTRY];
  };

  const handleReindexCorpusUnderNewEmbeddings = async () => {
    if (documents.length === 0 || reindexingEmbeddings) return;
    setReindexingEmbeddings(true);
    setReindexError(null);
    setReindexStatusMsg('Preparing corpus re-index under new embedding model…');
    try {
      for (let i = 0; i < documents.length; i++) {
        const doc = documents[i];
        setReindexStatusMsg(
          `Re-indexing ${i + 1}/${documents.length}: ${doc.title} (${doc.chunkingStrategy})…`
        );
        await reindexDocumentPipeline({
          document: doc,
          repository,
          chunkingStrategy: doc.chunkingStrategy,
          chunkSize: doc.chunkSize,
          chunkOverlap: doc.chunkOverlap,
          allowEmbeddingRelock: true,
          onProgress: (ev) => {
            setReindexStatusMsg(
              `[${i + 1}/${documents.length}] ${doc.title}: ${ev.message}`
            );
          },
        });
      }
      await onCorpusChanged();
      setReindexStatusMsg(null);
    } catch (err) {
      setReindexError(err instanceof Error ? err.message : 'Corpus re-indexing failed.');
    } finally {
      setReindexingEmbeddings(false);
    }
  };

  const handleRevertToLockedEmbedding = () => {
    if (!config.embeddingLock) return;
    assignRole('embedding', config.embeddingLock.providerId, config.embeddingLock.modelId);
  };

  const handleClearEmptyLock = () => {
    if (documents.length > 0) return;
    const next = lockEmbeddingSpace(null);
    onConfigChange(next);
  };

  const isLocalGateway =
    selectedProfile.kind === 'openai_compatible' && isLocalhostUrl(selectedProfile.baseUrl);

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto bg-white p-6 dark:bg-[#09090B]">
      <div className="mx-auto w-full max-w-7xl space-y-6">
        {/* Section 1: 1-Click Gateway Presets */}
        <section aria-labelledby="router-presets-heading" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2
                id="router-presets-heading"
                className="flex items-center gap-2 text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100"
              >
                <Waypoints className="h-4 w-4 text-zinc-500" aria-hidden="true" />
                Multi-Provider Router Gateways (FreeLLMAPI &amp; OpenAI-Compatible)
              </h2>
              <p className="mt-0.5 text-xs text-zinc-600 dark:text-zinc-400">
                Select a 1-click preset or configure any OpenAI-compatible router alongside Google Gemini Native.
              </p>
            </div>
            <div className="font-mono text-[11px] text-zinc-500">
              POST /chat/completions · POST /embeddings · GET /models
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {PRESET_ORDER.map((preset) => {
              const active = selectedProfile.presetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handleSelectPreset(preset.id)}
                  className={`flex flex-col items-start border p-3 text-left transition-colors ${
                    active
                      ? 'border-zinc-900 bg-zinc-900 text-white dark:border-zinc-100 dark:bg-zinc-100 dark:text-zinc-950'
                      : 'border-zinc-200 bg-zinc-50/70 text-zinc-900 hover:border-zinc-400 dark:border-zinc-800 dark:bg-[#111113] dark:text-zinc-100 dark:hover:border-zinc-600'
                  }`}
                >
                  <span className="text-xs font-semibold tracking-tight">{preset.shortLabel}</span>
                  <span
                    className={`mt-1 truncate font-mono text-[10px] ${
                      active ? 'opacity-80' : 'text-zinc-500'
                    }`}
                  >
                    {preset.hint}
                  </span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Section 2: Active Gateway Config & Connectivity Probe */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Gateway Configuration Card */}
          <div className="space-y-4 border border-zinc-200 bg-zinc-50/60 p-4 dark:border-zinc-800 dark:bg-[#111113] lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Server className="h-4 w-4 text-zinc-500" aria-hidden="true" />
                <h3 className="text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                  {selectedProfile.name}
                </h3>
              </div>
              <span className="border border-zinc-200 bg-white px-2 py-0.5 font-mono text-[10px] text-zinc-600 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-400">
                {selectedProfile.kind === 'gemini_native' ? '@google/genai' : 'OpenAI-Compatible'}
              </span>
            </div>

            {selectedProfile.kind === 'gemini_native' ? (
              <div className="space-y-3 border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#09090B]">
                <div className="flex items-center justify-between gap-2">
                  <div className="text-xs font-medium text-zinc-900 dark:text-zinc-100">
                    Direct Google Gemini Native Co-Provider
                  </div>
                  <span className="font-mono text-[11px] text-emerald-600 dark:text-emerald-400">
                    {geminiKeyStatus.mode === 'custom'
                      ? `Custom (${geminiKeyStatus.customKeyHint ?? 'active'})`
                      : geminiKeyStatus.mode === 'server_default'
                        ? 'Server Default Active'
                        : 'Key Required'}
                  </span>
                </div>
                <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                  Uses the server-side <span className="font-mono">@google/genai</span> proxy with
                  speculative rerank+stream (<span className="font-mono">gemini-decision-1</span> +{' '}
                  <span className="font-mono">gemini-3.5-flash-lite</span>) and 768d{' '}
                  <span className="font-mono">gemini-embedding-2</span>. Ideal as your locked
                  embedding provider or fallback co-provider.
                </p>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={onOpenGeminiKeyModal}
                    className="inline-flex items-center gap-1.5 border border-zinc-300 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#111113] dark:text-zinc-200 dark:hover:bg-zinc-800"
                  >
                    <KeyRound className="h-3.5 w-3.5" aria-hidden="true" />
                    Manage Gemini API Key
                  </button>
                  <button
                    type="button"
                    disabled={testingRouter}
                    onClick={() => void handleTestConnection()}
                    className="inline-flex items-center gap-1.5 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
                  >
                    {testingRouter ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    Test Connection
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="router-profile-name"
                      className="mb-1 block text-[11px] font-medium text-zinc-600 dark:text-zinc-400"
                    >
                      Gateway Name
                    </label>
                    <input
                      id="router-profile-name"
                      type="text"
                      value={selectedProfile.name}
                      onChange={(e) =>
                        updateProfile(selectedProfile.id, (p) => ({ ...p, name: e.target.value }))
                      }
                      className="w-full border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-950 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100 dark:focus:border-zinc-400"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="router-base-url"
                      className="mb-1 block text-[11px] font-medium text-zinc-600 dark:text-zinc-400"
                    >
                      Base URL (auto-normalizes trailing / and /v1)
                    </label>
                    <input
                      id="router-base-url"
                      type="text"
                      value={selectedProfile.baseUrl}
                      onChange={(e) =>
                        updateProfile(selectedProfile.id, (p) => ({
                          ...p,
                          baseUrl: e.target.value,
                        }))
                      }
                      placeholder="http://localhost:3001/v1"
                      spellCheck={false}
                      className="w-full border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-xs text-zinc-950 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100 dark:focus:border-zinc-400"
                    />
                  </div>
                </div>

                {/* Normalized Endpoint Preview + Vite Proxy Toggle */}
                <div className="flex flex-wrap items-center justify-between gap-2 border border-zinc-200 bg-white px-3 py-2 text-[11px] dark:border-zinc-800 dark:bg-[#09090B]">
                  <div className="min-w-0 flex-1 font-mono text-zinc-600 dark:text-zinc-400">
                    <span className="text-zinc-500">Normalized: </span>
                    <span className="break-all text-zinc-900 dark:text-zinc-100">
                      {normalizedUrlPreview}
                    </span>
                  </div>
                  {(isLocalGateway || selectedProfile.useViteProxy) && (
                    <label className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 font-mono text-[11px] text-zinc-700 dark:text-zinc-300">
                      <input
                        type="checkbox"
                        checked={selectedProfile.useViteProxy}
                        onChange={(e) =>
                          updateProfile(selectedProfile.id, (p) => ({
                            ...p,
                            useViteProxy: e.target.checked,
                          }))
                        }
                        className="h-3.5 w-3.5 accent-emerald-600"
                      />
                      Use Vite /router-proxy
                    </label>
                  )}
                </div>

                {/* Bearer Token (Session Memory Only) */}
                <div>
                  <div className="mb-1 flex items-center justify-between">
                    <label
                      htmlFor="router-api-key"
                      className="text-[11px] font-medium text-zinc-600 dark:text-zinc-400"
                    >
                      Bearer API Key (optional for local FreeLLMAPI · kept in session memory only)
                    </label>
                    <span className="font-mono text-[10px] text-zinc-500">
                      Authorization: Bearer &lt;key&gt;
                    </span>
                  </div>
                  <div className="relative flex items-center">
                    <input
                      id="router-api-key"
                      type={showApiKey ? 'text' : 'password'}
                      value={apiKeyDrafts[selectedProfile.id] ?? ''}
                      onChange={(e) => handleApiKeyInput(selectedProfile.id, e.target.value)}
                      placeholder="sk-... or router token (never written to localStorage)"
                      autoComplete="off"
                      spellCheck={false}
                      className="w-full border border-zinc-300 bg-white py-1.5 pr-9 pl-2.5 font-mono text-xs text-zinc-950 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100 dark:placeholder:text-zinc-600 dark:focus:border-zinc-400"
                    />
                    <button
                      type="button"
                      onClick={() => setShowApiKey((v) => !v)}
                      aria-label={showApiKey ? 'Hide router API key' : 'Show router API key'}
                      className="absolute right-2 p-1 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200"
                    >
                      {showApiKey ? (
                        <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                      ) : (
                        <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>

                {/* Optional Custom Headers */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-medium text-zinc-600 dark:text-zinc-400">
                      Custom Request Headers
                    </span>
                    <button
                      type="button"
                      onClick={handleAddCustomHeader}
                      className="inline-flex items-center gap-1 font-mono text-[11px] text-zinc-600 hover:text-zinc-950 dark:text-zinc-400 dark:hover:text-zinc-100"
                    >
                      <Plus className="h-3 w-3" aria-hidden="true" />
                      Add Header
                    </button>
                  </div>
                  {selectedProfile.customHeaders.length > 0 && (
                    <div className="space-y-1.5">
                      {selectedProfile.customHeaders.map((hdr, idx) => (
                        <div key={`hdr-${idx}`} className="flex items-center gap-1.5">
                          <input
                            type="text"
                            aria-label={`Custom header name ${idx + 1}`}
                            value={hdr.key}
                            onChange={(e) => handleUpdateCustomHeader(idx, 'key', e.target.value)}
                            placeholder="Header-Name"
                            className="w-40 border border-zinc-300 bg-white px-2 py-1 font-mono text-[11px] text-zinc-900 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100"
                          />
                          <input
                            type="text"
                            aria-label={`Custom header value ${idx + 1}`}
                            value={hdr.value}
                            onChange={(e) => handleUpdateCustomHeader(idx, 'value', e.target.value)}
                            placeholder="Header value"
                            className="min-w-0 flex-1 border border-zinc-300 bg-white px-2 py-1 font-mono text-[11px] text-zinc-900 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100"
                          />
                          <button
                            type="button"
                            onClick={() => handleRemoveCustomHeader(idx)}
                            aria-label={`Remove header ${hdr.key}`}
                            className="p-1 text-zinc-400 hover:text-red-500"
                          >
                            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Action Buttons */}
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <button
                    type="button"
                    disabled={fetchingModels || testingRouter}
                    onClick={() => void handleFetchLiveModels()}
                    className="inline-flex items-center gap-1.5 border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-900 hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100 dark:hover:bg-zinc-900"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${fetchingModels ? 'animate-spin' : ''}`}
                      aria-hidden="true"
                    />
                    {fetchingModels ? 'Fetching /models…' : 'Fetch Live Models'}
                  </button>

                  <button
                    type="button"
                    disabled={testingRouter || fetchingModels}
                    onClick={() => void handleTestConnection()}
                    className="inline-flex items-center gap-1.5 bg-zinc-900 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
                  >
                    {testingRouter ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    {testingRouter ? 'Probing Router…' : 'Test Connection'}
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Connectivity & Health Probe Telemetry Card */}
          <div className="flex flex-col justify-between border border-zinc-200 bg-zinc-50/60 p-4 dark:border-zinc-800 dark:bg-[#111113] lg:col-span-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="flex items-center gap-2 text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                  <Activity className="h-4 w-4 text-zinc-500" aria-hidden="true" />
                  Connectivity &amp; Health Probe
                </h3>
                {probeResult && (
                  <span
                    className={`font-mono text-[11px] font-semibold ${
                      probeResult.ok
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : 'text-red-600 dark:text-red-400'
                    }`}
                  >
                    {probeResult.ok ? 'HEALTHY' : 'FAILED'}
                  </span>
                )}
              </div>

              {fetchError && !probeResult && (
                <div
                  role="alert"
                  className="border border-red-500/40 bg-red-500/5 p-3 text-xs text-red-700 dark:text-red-300"
                >
                  {fetchError}
                </div>
              )}

              {probeResult ? (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-px border border-zinc-200 bg-zinc-200 dark:border-zinc-800 dark:bg-zinc-800">
                    <div className="bg-white p-2.5 dark:bg-[#09090B]">
                      <div className="text-[10px] text-zinc-500">GET /models</div>
                      <div className="mt-0.5 font-mono text-xs font-semibold tabular-nums text-zinc-950 dark:text-zinc-50">
                        {probeResult.modelsHttpStatus
                          ? `HTTP ${probeResult.modelsHttpStatus} · ${probeResult.modelsLatencyMs ?? 0}ms`
                          : 'Blocked / Unreachable'}
                      </div>
                    </div>
                    <div className="bg-white p-2.5 dark:bg-[#09090B]">
                      <div className="text-[10px] text-zinc-500">1-Token Chat Probe</div>
                      <div className="mt-0.5 font-mono text-xs font-semibold tabular-nums text-zinc-950 dark:text-zinc-50">
                        {probeResult.chatHttpStatus
                          ? `HTTP ${probeResult.chatHttpStatus} · ${probeResult.chatLatencyMs ?? 0}ms`
                          : 'Not completed'}
                      </div>
                    </div>
                    <div className="bg-white p-2.5 dark:bg-[#09090B]">
                      <div className="text-[10px] text-zinc-500">X-Routed-Via Header</div>
                      <div className="mt-0.5 truncate font-mono text-xs font-semibold text-emerald-600 dark:text-emerald-400">
                        {probeResult.routedVia ?? 'Not exposed by gateway'}
                      </div>
                    </div>
                    <div className="bg-white p-2.5 dark:bg-[#09090B]">
                      <div className="text-[10px] text-zinc-500">Resolved Model / RTT</div>
                      <div className="mt-0.5 flex items-baseline justify-between gap-2 font-mono text-xs tabular-nums text-zinc-900 dark:text-zinc-100">
                        <span className="min-w-0 truncate" title={probeResult.resolvedModel ?? undefined}>
                          {probeResult.resolvedModel ?? '—'}
                        </span>
                        <span className="shrink-0 text-[11px] text-zinc-500 dark:text-zinc-400">
                          {probeResult.totalLatencyMs}ms
                        </span>
                      </div>
                    </div>
                  </div>

                  {probeResult.ok ? (
                    <div
                      role="status"
                      className="flex items-start gap-2 border border-emerald-500/40 bg-emerald-500/5 p-3 text-xs text-emerald-800 dark:text-emerald-300"
                    >
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                      <div>
                        Gateway verified ({probeResult.discoveredModelCount} models available).
                        {probeResult.routedVia && (
                          <span>
                            {' '}
                            Served upstream via{' '}
                            <span className="font-mono font-semibold">{probeResult.routedVia}</span>.
                          </span>
                        )}
                      </div>
                    </div>
                  ) : (
                    <div
                      role="alert"
                      className="space-y-1.5 border border-amber-500/50 bg-amber-500/5 p-3 text-xs"
                    >
                      <div className="flex items-start gap-2 font-medium text-amber-800 dark:text-amber-300">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                        <span>{probeResult.errorMessage}</span>
                      </div>
                      {probeResult.diagnosticAction && (
                        <p className="pl-6 leading-relaxed text-zinc-700 dark:text-zinc-300">
                          {probeResult.diagnosticAction}
                        </p>
                      )}
                    </div>
                  )}
                </div>
              ) : (
                <div className="border border-zinc-200 bg-white p-4 text-xs leading-relaxed text-zinc-600 dark:border-zinc-800 dark:bg-[#09090B] dark:text-zinc-400">
                  Click <span className="font-medium text-zinc-900 dark:text-zinc-100">Test Connection</span>{' '}
                  to execute a live <span className="font-mono">GET /v1/models</span> catalog request
                  followed by a minimal 1-token <span className="font-mono">POST /v1/chat/completions</span>{' '}
                  probe. Captures HTTP status, round-trip latency, and the{' '}
                  <span className="font-mono">X-Routed-Via</span> upstream header.
                </div>
              )}
            </div>

            <div className="mt-4 border-t border-zinc-200 pt-2.5 font-mono text-[10px] text-zinc-500 dark:border-zinc-800">
              Resilience: 429 exponential backoff + jitter · AbortController · SSE data: [DONE]
            </div>
          </div>
        </section>

        {/* Section 3: Live Model Catalog Discovery */}
        <section className="border border-zinc-200 bg-zinc-50/60 p-4 dark:border-zinc-800 dark:bg-[#111113]">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                Live Model Catalog — {selectedProfile.name}
              </h3>
              <p className="mt-0.5 text-[11px] text-zinc-500">
                <span className="font-mono">auto</span> is pinned at the top for FreeLLMAPI smart routing. Live{' '}
                <span className="font-mono">execution_status</span> badges appear when reported by the router.
              </p>
            </div>
            <div className="flex items-center gap-2">
              {lastCatalogMeta && lastCatalogMeta.profileId === selectedProfile.id && (
                <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                  HTTP {lastCatalogMeta.httpStatus} · {lastCatalogMeta.count} models ·{' '}
                  {lastCatalogMeta.latencyMs}ms
                  {lastCatalogMeta.routedVia ? ` · via ${lastCatalogMeta.routedVia}` : ''}
                </span>
              )}
              <div className="relative">
                <Search
                  className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-zinc-400"
                  aria-hidden="true"
                />
                <input
                  type="text"
                  aria-label="Search discovered models"
                  value={catalogSearch}
                  onChange={(e) => setCatalogSearch(e.target.value)}
                  placeholder="Filter models…"
                  className="w-48 border border-zinc-300 bg-white py-1 pr-2.5 pl-8 text-xs text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100 dark:placeholder:text-zinc-600"
                />
              </div>
            </div>
          </div>

          <div className="max-h-64 overflow-y-auto border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-[#09090B]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 bg-zinc-50 text-[11px] text-zinc-500 dark:border-zinc-800 dark:bg-[#111113]">
                  <th className="px-3 py-2">Model ID</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Owner / Upstream</th>
                  <th className="px-3 py-2 text-right">Quick Assign Role</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-200 dark:divide-zinc-800">
                {filteredCatalog.length === 0 ? (
                  <tr>
                    <td colSpan={4} className="px-4 py-6 text-center text-zinc-500">
                      No models match &ldquo;{catalogSearch}&rdquo;.
                    </td>
                  </tr>
                ) : (
                  filteredCatalog.map((entry) => {
                    const isGenAssigned =
                      config.routing.generation.providerId === selectedProfile.id &&
                      config.routing.generation.modelId === entry.id;
                    const isRerankAssigned =
                      config.routing.rerankAndJudge.providerId === selectedProfile.id &&
                      config.routing.rerankAndJudge.modelId === entry.id;
                    const isEmbedAssigned =
                      config.routing.embedding.providerId === selectedProfile.id &&
                      config.routing.embedding.modelId === entry.id;

                    return (
                      <tr
                        key={entry.id}
                        className="hover:bg-zinc-50 dark:hover:bg-[#111113]/80"
                      >
                        <td className="px-3 py-2">
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs font-medium text-zinc-950 dark:text-zinc-50">
                              {entry.id}
                            </span>
                            {entry.isAuto && (
                              <span className="border border-zinc-300 bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] text-zinc-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                                smart router
                              </span>
                            )}
                          </div>
                          {entry.label !== entry.id && (
                            <div className="text-[11px] text-zinc-500">{entry.label}</div>
                          )}
                        </td>
                        <td className="px-3 py-2">
                          <ExecutionStatusBadge status={entry.executionStatus} />
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px] text-zinc-500">
                          {entry.ownedBy ?? '—'}
                        </td>
                        <td className="px-3 py-2 text-right">
                          <div className="inline-flex flex-wrap justify-end gap-1">
                            <button
                              type="button"
                              onClick={() => assignRole('generation', selectedProfile.id, entry.id)}
                              className={`border px-2 py-0.5 font-mono text-[10px] transition-colors ${
                                isGenAssigned
                                  ? 'border-emerald-600 bg-emerald-600 text-white'
                                  : 'border-zinc-300 bg-white text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#111113] dark:text-zinc-300 dark:hover:bg-zinc-800'
                              }`}
                            >
                              {isGenAssigned ? 'Answer ✓' : 'Set Answer'}
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                assignRole('rerankAndJudge', selectedProfile.id, entry.id)
                              }
                              className={`border px-2 py-0.5 font-mono text-[10px] transition-colors ${
                                isRerankAssigned
                                  ? 'border-emerald-600 bg-emerald-600 text-white'
                                  : 'border-zinc-300 bg-white text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#111113] dark:text-zinc-300 dark:hover:bg-zinc-800'
                              }`}
                            >
                              {isRerankAssigned ? 'Rerank/Judge ✓' : 'Set Rerank/Judge'}
                            </button>
                            {(entry.supportsEmbeddings ||
                              selectedProfile.kind === 'openai_compatible') && (
                              <button
                                type="button"
                                onClick={() =>
                                  assignRole('embedding', selectedProfile.id, entry.id)
                                }
                                className={`border px-2 py-0.5 font-mono text-[10px] transition-colors ${
                                  isEmbedAssigned
                                    ? 'border-emerald-600 bg-emerald-600 text-white'
                                    : 'border-zinc-300 bg-white text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#111113] dark:text-zinc-300 dark:hover:bg-zinc-800'
                                }`}
                              >
                                {isEmbedAssigned ? 'Embed ✓' : 'Set Embed'}
                              </button>
                            )}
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

        {/* Section 4: Split Role Routing & Vector Dimension Lock */}
        <section aria-labelledby="split-role-heading" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3
                id="split-role-heading"
                className="flex items-center gap-2 text-xs font-semibold tracking-tight text-zinc-900 dark:text-zinc-100"
              >
                <Layers className="h-4 w-4 text-zinc-500" aria-hidden="true" />
                Split Role Routing &amp; Vector Dimension Lock
              </h3>
              <p className="mt-0.5 text-xs text-zinc-600 dark:text-zinc-400">
                Assign models independently by RAG stage. Switching chat or reranker models never breaks indexed vectors.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            {(
              [
                {
                  role: 'generation' as const,
                  title: 'Answer Generation Model',
                  desc: 'Streams strictly grounded [N] cited answers & draft eval questions.',
                },
                {
                  role: 'rerankAndJudge' as const,
                  title: 'Reranker & Eval Judge Model',
                  desc: 'Scores retrieved passage relevance and grades groundedness in Eval Lab.',
                },
                {
                  role: 'embedding' as const,
                  title: 'Embedding Model (Dimension-Locked)',
                  desc: 'Produces dense vectors via Gemini Native or router /v1/embeddings.',
                },
              ] as const
            ).map((stage) => {
              const current = config.routing[stage.role];
              const providerModels = getModelsForProvider(current.providerId, stage.role);
              const modelOptions = providerModels.some((m) => m.id === current.modelId)
                ? providerModels
                : [
                    {
                      id: current.modelId,
                      label: current.modelId,
                      isAuto: current.modelId === 'auto',
                    },
                    ...providerModels,
                  ];

              return (
                <div
                  key={stage.role}
                  className="flex flex-col justify-between space-y-3 border border-zinc-200 bg-zinc-50/60 p-4 dark:border-zinc-800 dark:bg-[#111113]"
                >
                  <div>
                    <div className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                      {stage.title}
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-zinc-500">{stage.desc}</p>
                  </div>

                  <div className="space-y-2.5">
                    <div>
                      <label
                        htmlFor={`role-provider-${stage.role}`}
                        className="mb-1 block text-[11px] text-zinc-500"
                      >
                        Gateway Provider
                      </label>
                      <select
                        id={`role-provider-${stage.role}`}
                        value={current.providerId}
                        onChange={(e) => {
                          const nextProviderId = e.target.value;
                          const nextProvider = config.profiles.find((p) => p.id === nextProviderId);
                          const nextModel =
                            nextProvider?.kind === 'gemini_native'
                              ? stage.role === 'embedding'
                                ? GEMINI_NATIVE_MODELS.embedding
                                : stage.role === 'rerankAndJudge'
                                  ? GEMINI_NATIVE_MODELS.reranker
                                  : GEMINI_NATIVE_MODELS.generation
                              : stage.role === 'embedding'
                                ? nextProvider?.defaultEmbeddingModel || 'text-embedding-3-small'
                                : nextProvider?.defaultChatModel || 'auto';
                          assignRole(stage.role, nextProviderId, nextModel);
                        }}
                        className="w-full border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-900 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100"
                      >
                        {config.profiles.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.name}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label
                        htmlFor={`role-model-${stage.role}`}
                        className="mb-1 block text-[11px] text-zinc-500"
                      >
                        Model ID
                      </label>
                      <select
                        id={`role-model-${stage.role}`}
                        value={current.modelId}
                        onChange={(e) => assignRole(stage.role, current.providerId, e.target.value)}
                        className="w-full border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-xs text-zinc-900 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100"
                      >
                        {modelOptions.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.id}
                            {m.executionStatus ? ` [${m.executionStatus}]` : ''}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Vector Dimension Lock Safeguard Banner */}
          <div
            className={`border p-4 text-xs ${
              documents.length > 0 && !embeddingCompat.compatible
                ? 'border-amber-500/60 bg-amber-500/5'
                : 'border-zinc-200 bg-zinc-50/60 dark:border-zinc-800 dark:bg-[#111113]'
            }`}
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="flex items-start gap-2.5">
                {documents.length > 0 && !embeddingCompat.compatible ? (
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-amber-500"
                    aria-hidden="true"
                  />
                ) : (
                  <Lock className="mt-0.5 h-4 w-4 shrink-0 text-emerald-500" aria-hidden="true" />
                )}
                <div className="space-y-1">
                  <div className="font-semibold text-zinc-900 dark:text-zinc-100">
                    Vector Dimension Lock Safeguard
                  </div>
                  {config.embeddingLock ? (
                    <div className="font-mono text-[11px] text-zinc-600 dark:text-zinc-400">
                      Locked Collection Space:{' '}
                      <span className="text-zinc-950 dark:text-zinc-100">
                        {config.embeddingLock.providerName} · {config.embeddingLock.modelId} ·{' '}
                        {config.embeddingLock.dimensions}d
                      </span>{' '}
                      ({documents.length} indexed {documents.length === 1 ? 'document' : 'documents'})
                    </div>
                  ) : (
                    <div className="text-zinc-600 dark:text-zinc-400">
                      No collection lock recorded yet. The first indexed document will automatically
                      lock the embedding model and vector dimension (<span className="font-mono">dims</span>).
                    </div>
                  )}

                  {documents.length > 0 && !embeddingCompat.compatible ? (
                    <p className="text-amber-800 dark:text-amber-300">{embeddingCompat.reason}</p>
                  ) : (
                    <p className="flex items-center gap-1.5 text-[11px] text-zinc-500">
                      <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                      Answer Generation and Reranker/Judge models can be swapped freely without affecting vector search.
                    </p>
                  )}

                  {reindexStatusMsg && (
                    <div className="font-mono text-[11px] text-emerald-600 dark:text-emerald-400">
                      {reindexStatusMsg}
                    </div>
                  )}
                  {reindexError && (
                    <div className="font-mono text-[11px] text-red-600 dark:text-red-400">
                      {reindexError}
                    </div>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {documents.length > 0 && !embeddingCompat.compatible && (
                  <>
                    <button
                      type="button"
                      disabled={reindexingEmbeddings}
                      onClick={handleRevertToLockedEmbedding}
                      className="border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-200"
                    >
                      Keep Locked Model
                    </button>
                    <button
                      type="button"
                      disabled={reindexingEmbeddings}
                      onClick={() => void handleReindexCorpusUnderNewEmbeddings()}
                      className="inline-flex items-center gap-1.5 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
                    >
                      <RefreshCw
                        className={`h-3.5 w-3.5 ${reindexingEmbeddings ? 'animate-spin' : ''}`}
                        aria-hidden="true"
                      />
                      {reindexingEmbeddings ? 'Re-indexing Corpus…' : 'Re-index Corpus Under New Embeddings'}
                    </button>
                  </>
                )}
                {documents.length === 0 && config.embeddingLock && (
                  <button
                    type="button"
                    onClick={handleClearEmptyLock}
                    className="border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-300"
                  >
                    Reset Lock
                  </button>
                )}
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
