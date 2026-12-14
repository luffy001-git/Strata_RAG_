import type {
  ModelCatalogEntry,
  MultiProviderRouterConfig,
  ProviderPresetId,
  ProviderProfile,
} from './types';

export const GEMINI_NATIVE_PROFILE_ID = 'gemini_native';
export const FREELMAPI_LOCAL_PROFILE_ID = 'freellmapi_local';
export const FREELMAPI_DESKTOP_PROFILE_ID = 'freellmapi_desktop';
export const CUSTOM_OPENAI_PROFILE_ID = 'custom_openai';

export const GEMINI_NATIVE_MODELS = {
  generation: 'gemini-3.5-flash-lite',
  reranker: 'gemini-decision-1',
  embedding: 'gemini-embedding-2',
  embeddingDims: 768,
} as const;

export const AUTO_ROUTER_MODEL_ENTRY: ModelCatalogEntry = {
  id: 'auto',
  label: 'auto (FreeLLMAPI Smart Routing)',
  ownedBy: 'freellmapi-router',
  executionStatus: 'ready',
  isAuto: true,
};

export const GEMINI_NATIVE_CATALOG: ModelCatalogEntry[] = [
  {
    id: 'gemini-3.5-flash-lite',
    label: 'gemini-3.5-flash-lite (Fast Grounded Generation & Judge)',
    ownedBy: 'google-genai',
    executionStatus: 'ready',
    isAuto: false,
  },
  {
    id: 'gemini-decision-1',
    label: 'gemini-decision-1 (Zero-Token Calibrated Reranker)',
    ownedBy: 'google-genai',
    executionStatus: 'ready',
    isAuto: false,
  },
  {
    id: 'gemini-embedding-2',
    label: 'gemini-embedding-2 (768d Dense Embeddings)',
    ownedBy: 'google-genai',
    executionStatus: 'ready',
    isAuto: false,
    supportsEmbeddings: true,
  },
];

export const BUILTIN_PROVIDER_PRESETS: Record<ProviderPresetId, ProviderProfile> = {
  gemini_native: {
    id: GEMINI_NATIVE_PROFILE_ID,
    name: 'Google Gemini Native (@google/genai)',
    kind: 'gemini_native',
    presetId: 'gemini_native',
    baseUrl: '/api/gemini',
    useViteProxy: false,
    customHeaders: [],
    defaultChatModel: GEMINI_NATIVE_MODELS.generation,
    defaultEmbeddingModel: GEMINI_NATIVE_MODELS.embedding,
  },
  freellmapi_local: {
    id: FREELMAPI_LOCAL_PROFILE_ID,
    name: 'FreeLLMAPI Local Server',
    kind: 'openai_compatible',
    presetId: 'freellmapi_local',
    baseUrl: 'http://localhost:3001/v1',
    useViteProxy: false,
    customHeaders: [],
    defaultChatModel: 'auto',
    defaultEmbeddingModel: 'text-embedding-3-small',
  },
  freellmapi_desktop: {
    id: FREELMAPI_DESKTOP_PROFILE_ID,
    name: 'FreeLLMAPI Desktop App',
    kind: 'openai_compatible',
    presetId: 'freellmapi_desktop',
    baseUrl: 'http://127.0.0.1:31415/v1',
    useViteProxy: false,
    customHeaders: [],
    defaultChatModel: 'auto',
    defaultEmbeddingModel: 'text-embedding-3-small',
  },
  custom_openai: {
    id: CUSTOM_OPENAI_PROFILE_ID,
    name: 'Custom OpenAI-Compatible Router',
    kind: 'openai_compatible',
    presetId: 'custom_openai',
    baseUrl: 'https://openrouter.ai/api/v1',
    useViteProxy: false,
    customHeaders: [],
    defaultChatModel: 'auto',
    defaultEmbeddingModel: 'text-embedding-3-small',
  },
};

export function createDefaultRouterConfig(): MultiProviderRouterConfig {
  return {
    profiles: [
      { ...BUILTIN_PROVIDER_PRESETS.gemini_native },
      { ...BUILTIN_PROVIDER_PRESETS.freellmapi_local },
      { ...BUILTIN_PROVIDER_PRESETS.freellmapi_desktop },
      { ...BUILTIN_PROVIDER_PRESETS.custom_openai },
    ],
    activeProfileId: FREELMAPI_LOCAL_PROFILE_ID,
    routing: {
      generation: {
        providerId: GEMINI_NATIVE_PROFILE_ID,
        modelId: GEMINI_NATIVE_MODELS.generation,
      },
      rerankAndJudge: {
        providerId: GEMINI_NATIVE_PROFILE_ID,
        modelId: GEMINI_NATIVE_MODELS.reranker,
      },
      embedding: {
        providerId: GEMINI_NATIVE_PROFILE_ID,
        modelId: GEMINI_NATIVE_MODELS.embedding,
      },
    },
    embeddingLock: null,
  };
}
