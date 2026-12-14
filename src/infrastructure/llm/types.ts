import { z } from 'zod';

export const ProviderKindSchema = z.enum(['gemini_native', 'openai_compatible']);
export type ProviderKind = z.infer<typeof ProviderKindSchema>;

export const ProviderPresetIdSchema = z.enum([
  'gemini_native',
  'freellmapi_local',
  'freellmapi_desktop',
  'custom_openai',
]);
export type ProviderPresetId = z.infer<typeof ProviderPresetIdSchema>;

export const CustomHeaderSchema = z.object({
  key: z.string().min(1).max(128),
  value: z.string().max(1024),
});
export type CustomHeader = z.infer<typeof CustomHeaderSchema>;

export const ProviderProfileSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1).max(80),
  kind: ProviderKindSchema,
  presetId: ProviderPresetIdSchema,
  baseUrl: z.string().max(512),
  useViteProxy: z.boolean().default(false),
  customHeaders: z.array(CustomHeaderSchema).default([]),
  defaultChatModel: z.string().min(1).default('auto'),
  defaultEmbeddingModel: z.string().default(''),
});
export type ProviderProfile = z.infer<typeof ProviderProfileSchema>;

export const ModelExecutionStatusSchema = z.enum(['ready', 'exhausted', 'needsKey']);
export type ModelExecutionStatus = z.infer<typeof ModelExecutionStatusSchema>;

export const ModelCatalogEntrySchema = z.object({
  id: z.string().min(1),
  label: z.string().min(1),
  ownedBy: z.string().optional(),
  executionStatus: ModelExecutionStatusSchema.optional(),
  isAuto: z.boolean().default(false),
  contextLength: z.number().int().positive().optional(),
  supportsEmbeddings: z.boolean().optional(),
});
export type ModelCatalogEntry = z.infer<typeof ModelCatalogEntrySchema>;

export type PipelineRole = 'generation' | 'rerankAndJudge' | 'embedding';

export const RoleAssignmentSchema = z.object({
  providerId: z.string().min(1),
  modelId: z.string().min(1),
});
export type RoleAssignment = z.infer<typeof RoleAssignmentSchema>;

export const RoleRoutingConfigSchema = z.object({
  generation: RoleAssignmentSchema,
  rerankAndJudge: RoleAssignmentSchema,
  embedding: RoleAssignmentSchema,
});
export type RoleRoutingConfig = z.infer<typeof RoleRoutingConfigSchema>;

export const EmbeddingDimensionLockSchema = z.object({
  providerId: z.string().min(1),
  providerName: z.string().min(1),
  modelId: z.string().min(1),
  dimensions: z.number().int().positive(),
  lockedAt: z.string(),
});
export type EmbeddingDimensionLock = z.infer<typeof EmbeddingDimensionLockSchema>;

export const MultiProviderRouterConfigSchema = z.object({
  profiles: z.array(ProviderProfileSchema).min(1),
  activeProfileId: z.string().min(1),
  routing: RoleRoutingConfigSchema,
  embeddingLock: EmbeddingDimensionLockSchema.nullable().default(null),
});
export type MultiProviderRouterConfig = z.infer<typeof MultiProviderRouterConfigSchema>;

export interface RouterHealthProbeResult {
  ok: boolean;
  checkedAt: string;
  normalizedBaseUrl: string;
  effectiveEndpoint: string;
  modelsHttpStatus: number | null;
  chatHttpStatus: number | null;
  modelsLatencyMs: number | null;
  chatLatencyMs: number | null;
  totalLatencyMs: number;
  discoveredModelCount: number;
  routedVia: string | null;
  resolvedModel: string | null;
  errorMessage: string | null;
  diagnosticKind: 'none' | 'cors_or_mixed_content' | 'auth' | 'not_found' | 'network' | 'upstream';
  diagnosticAction: string | null;
}

export interface RouteAttribution {
  providerId: string;
  providerName: string;
  modelId: string;
  resolvedModel?: string | null;
  routedVia?: string | null;
}
