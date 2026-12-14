import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  RotateCcw,
  ShieldCheck,
  Waypoints,
  X,
} from 'lucide-react';
import {
  clearCustomApiKey,
  saveCustomApiKey,
  type ApiKeyStatus,
} from '../../infrastructure/api/geminiClient';
import { getProfileById } from '../../infrastructure/llm/routerService';
import type { MultiProviderRouterConfig } from '../../infrastructure/llm/types';

interface ApiKeyModalProps {
  open: boolean;
  status: ApiKeyStatus;
  routerConfig?: MultiProviderRouterConfig;
  onOpenFullRouter?: () => void;
  onClose: () => void;
  onStatusChange: (nextStatus: ApiKeyStatus) => void;
}

export const ApiKeyModal: React.FC<ApiKeyModalProps> = ({
  open,
  status,
  routerConfig,
  onOpenFullRouter,
  onClose,
  onStatusChange,
}) => {
  const [mounted, setMounted] = useState(open);
  const [visible, setVisible] = useState(false);
  const [inputKey, setInputKey] = useState('');
  const [showKey, setShowKey] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setMounted(true);
      setErrorMsg(null);
      setSuccessMsg(null);
      setShowKey(false);
      let raf2 = 0;
      const raf1 = window.requestAnimationFrame(() => {
        raf2 = window.requestAnimationFrame(() => setVisible(true));
      });
      const focusTimer = window.setTimeout(() => inputRef.current?.focus(), 140);
      return () => {
        window.cancelAnimationFrame(raf1);
        window.cancelAnimationFrame(raf2);
        window.clearTimeout(focusTimer);
      };
    }

    setVisible(false);
    const unmountTimer = window.setTimeout(() => setMounted(false), 220);
    return () => window.clearTimeout(unmountTimer);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !submitting && !clearing) {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose, submitting, clearing]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = inputKey.trim();
    if (!trimmed) {
      setErrorMsg('Enter a Gemini API key to verify and activate.');
      return;
    }

    setSubmitting(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    try {
      const result = await saveCustomApiKey(trimmed);
      onStatusChange({
        mode: result.mode,
        hasServerDefault: result.hasServerDefault,
        customKeyHint: result.customKeyHint,
        updatedAt: result.updatedAt,
      });
      setInputKey('');
      setShowKey(false);
      setSuccessMsg(
        `Verified in ${result.latencyMs}ms · All endpoints now use ${result.customKeyHint ?? 'your custom key'}.`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to verify API key.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleClear = async () => {
    setClearing(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    try {
      const next = await clearCustomApiKey();
      onStatusChange(next);
      setInputKey('');
      setSuccessMsg(
        next.hasServerDefault
          ? 'Custom key removed · Reverted to server default key.'
          : 'Custom key removed.'
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to remove custom key.');
    } finally {
      setClearing(false);
    }
  };

  const busy = submitting || clearing;
  const activeGenProfile = routerConfig
    ? getProfileById(routerConfig, routerConfig.routing.generation.providerId)
    : null;
  const activeEmbedProfile = routerConfig
    ? getProfileById(routerConfig, routerConfig.routing.embedding.providerId)
    : null;

  if (!mounted) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-labelledby="api-key-modal-title"
    >
      {/* Dimmed backdrop */}
      <div
        onClick={() => {
          if (!busy) onClose();
        }}
        aria-hidden="true"
        className={`fixed inset-0 bg-[#1C1917]/30 backdrop-blur-[2px] transition-opacity duration-200 ${
          visible ? 'opacity-100' : 'opacity-0'
        }`}
      />

      {/* Slide-over Editorial Pastel Drawer */}
      <aside
        className={`relative z-10 flex h-full w-full max-w-md flex-col border-l border-[#E7E5E4] bg-white shadow-2xl transition-transform duration-200 ease-[cubic-bezier(0.16,1,0.3,1)] dark:border-white/[0.08] dark:bg-[#14141A] ${
          visible ? 'translate-x-0' : 'translate-x-full'
        }`}
      >
        {/* Unbroken h-14 Header */}
        <div className="flex h-14 shrink-0 items-center justify-between border-b border-[#E7E5E4] px-5 dark:border-white/[0.08]">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#C7D2FE] bg-[#EEF2FF] text-[#6366F1] dark:border-indigo-400/35 dark:bg-indigo-500/15 dark:text-indigo-300">
              <KeyRound className="h-4 w-4" aria-hidden="true" />
            </div>
            <div>
              <h2
                id="api-key-modal-title"
                className="font-display text-sm font-semibold tracking-tight text-[#1C1917] dark:text-zinc-50"
              >
                Router &amp; API Keys
              </h2>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <kbd className="hidden rounded-md border border-[#E7E5E4] bg-[#F4F2ED] px-1.5 py-0.5 font-mono text-[10px] text-[#57534E] dark:border-white/[0.08] dark:bg-white/[0.05] dark:text-zinc-400 sm:inline-block">
              Esc
            </kbd>
            <button
              type="button"
              onClick={onClose}
              disabled={busy}
              aria-label="Close Router and API Keys drawer"
              className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[#57534E] transition-colors hover:bg-[#F4F2ED] hover:text-[#1C1917] disabled:opacity-40 dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-zinc-100"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>

        <form id="api-key-drawer-form" onSubmit={handleSubmit} className="flex min-h-0 flex-1 flex-col">
          <div className="flex-1 space-y-5 overflow-y-auto p-5">
            {/* Active Multi-Provider Route Summary */}
            {routerConfig && activeGenProfile && activeEmbedProfile && (
              <section className="studio-well rounded-xl p-4">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs font-semibold text-[#1C1917] dark:text-zinc-100">
                    <Waypoints className="h-3.5 w-3.5 text-[#6366F1]" aria-hidden="true" />
                    Active Split Routing
                  </div>
                  {onOpenFullRouter && (
                    <button
                      type="button"
                      onClick={() => {
                        onClose();
                        onOpenFullRouter();
                      }}
                      className="inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2.5 text-xs font-medium text-[#4F46E5] transition-colors hover:bg-[#EEF2FF] dark:text-indigo-300 dark:hover:bg-indigo-500/15"
                    >
                      Configure Router
                      <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  )}
                </div>

                <div className="mt-3 space-y-2 font-mono text-[11px] tabular-nums">
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-[#57534E] dark:text-zinc-400">Generation</span>
                    <span className="truncate font-medium text-[#1C1917] dark:text-zinc-100">
                      {activeGenProfile.name} · {routerConfig.routing.generation.modelId}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-[#57534E] dark:text-zinc-400">Rerank / Judge</span>
                    <span className="truncate font-medium text-[#1C1917] dark:text-zinc-100">
                      {routerConfig.routing.rerankAndJudge.modelId}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-[#57534E] dark:text-zinc-400">Embeddings</span>
                    <span className="truncate font-medium text-[#047857] dark:text-emerald-400">
                      {activeEmbedProfile.name} · {routerConfig.routing.embedding.modelId}
                    </span>
                  </div>
                </div>
              </section>
            )}

            {/* Active Gemini Credential Status */}
            <section className="studio-well rounded-xl p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[#1C1917] dark:text-zinc-200">
                  Gemini API Key Status
                </span>
                {status.mode === 'custom' ? (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-0.5 font-mono text-[11px] font-medium text-[#047857] dark:border-emerald-500/30 dark:bg-emerald-500/12 dark:text-emerald-300">
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    Custom ({status.customKeyHint ?? 'active'})
                  </span>
                ) : status.mode === 'server_default' ? (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-0.5 font-mono text-[11px] font-medium text-[#047857] dark:border-emerald-500/30 dark:bg-emerald-500/12 dark:text-emerald-300">
                    <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                    Server Default
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-[#FED7AA] bg-[#FFF7ED] px-2 py-0.5 font-mono text-[11px] font-medium text-[#C2410C] dark:border-orange-400/30 dark:bg-orange-500/12 dark:text-orange-300">
                    <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
                    Not Configured
                  </span>
                )}
              </div>
              <p className="mt-2 text-xs leading-relaxed text-[#57534E] dark:text-zinc-400">
                {status.mode === 'custom'
                  ? 'All Gemini embeddings, reranking, grounded generation, and eval judge calls currently route through your custom key.'
                  : status.mode === 'server_default'
                    ? 'Requests currently use the server default key. Paste your own Gemini API key below to switch instantly.'
                    : 'Enter a valid Gemini API key to activate document indexing, reranking, grounded QA, and evaluations.'}
              </p>
            </section>

            {/* Key Entry Input */}
            <div className="space-y-3">
              <div>
                <label
                  htmlFor="gemini-api-key-input"
                  className="mb-1.5 block text-xs font-medium text-[#1C1917] dark:text-zinc-300"
                >
                  {status.mode === 'custom' ? 'Replace Gemini API Key' : 'Add Gemini API Key'}
                </label>
                <div className="relative flex items-center">
                  <input
                    ref={inputRef}
                    id="gemini-api-key-input"
                    type={showKey ? 'text' : 'password'}
                    value={inputKey}
                    onChange={(e) => {
                      setInputKey(e.target.value);
                      if (errorMsg) setErrorMsg(null);
                    }}
                    placeholder="AIza..."
                    autoComplete="off"
                    spellCheck={false}
                    disabled={busy}
                    className="h-10 w-full rounded-lg border border-[#E7E5E4] bg-[#F4F2ED] pr-10 pl-3 font-mono text-xs text-[#1C1917] placeholder:text-[#78716C] transition-colors focus:border-[#6366F1] focus:bg-white focus:outline-none disabled:opacity-60 dark:border-white/[0.1] dark:bg-black/40 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-indigo-400 dark:focus:bg-black/60"
                  />
                  <button
                    type="button"
                    onClick={() => setShowKey((prev) => !prev)}
                    aria-label={showKey ? 'Hide API key' : 'Show API key'}
                    disabled={busy}
                    className="absolute right-2 rounded-md p-1.5 text-[#57534E] transition-colors hover:text-[#1C1917] dark:text-zinc-400 dark:hover:text-zinc-200"
                  >
                    {showKey ? (
                      <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                  </button>
                </div>
              </div>

              {errorMsg && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-lg border border-[#FECDD3] bg-[#FFF1F2] p-3 text-xs text-[#BE123C] dark:border-rose-500/40 dark:bg-rose-500/12 dark:text-rose-300"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{errorMsg}</span>
                </div>
              )}

              {successMsg && (
                <div
                  role="status"
                  className="flex items-start gap-2 rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] p-3 text-xs text-[#047857] dark:border-emerald-500/40 dark:bg-emerald-500/12 dark:text-emerald-300"
                >
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{successMsg}</span>
                </div>
              )}

              <p className="text-[11px] leading-relaxed text-[#57534E] dark:text-zinc-400">
                Keys are verified server-side and kept strictly in session memory — never written to
                localStorage or sent to third-party origins.
              </p>
            </div>
          </div>

          {/* Symmetric Drawer Footer */}
          <div className="flex items-center justify-between gap-3 border-t border-[#E7E5E4] px-5 py-4 dark:border-white/[0.08]">
            {status.mode === 'custom' ? (
              <button
                type="button"
                onClick={handleClear}
                disabled={busy}
                className="inline-flex h-9 cursor-pointer items-center justify-center gap-2 rounded-lg border border-[#E7E5E4] bg-white px-3.5 text-xs font-medium text-[#1C1917] transition-colors hover:bg-[#F4F2ED] disabled:opacity-50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-200 dark:hover:bg-white/[0.08]"
              >
                {clearing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                {status.hasServerDefault ? 'Revert to Default' : 'Remove Key'}
              </button>
            ) : (
              <button
                type="button"
                onClick={onClose}
                disabled={busy}
                className="inline-flex h-9 cursor-pointer items-center justify-center gap-2 rounded-lg border border-[#E7E5E4] bg-white px-3.5 text-xs font-medium text-[#57534E] transition-colors hover:bg-[#F4F2ED] hover:text-[#1C1917] disabled:opacity-50 dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:bg-white/[0.08]"
              >
                Cancel
              </button>
            )}

            <button
              type="submit"
              disabled={busy || inputKey.trim().length === 0}
              className="inline-flex h-9 cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#6366F1] px-3.5 text-xs font-medium text-white shadow-[0_1px_2px_rgba(99,102,241,0.28)] transition-all hover:bg-[#4F46E5] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-45"
            >
              {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
              {submitting
                ? 'Verifying…'
                : status.mode === 'custom'
                  ? 'Verify & Update Key'
                  : 'Verify & Save Key'}
            </button>
          </div>
        </form>
      </aside>
    </div>
  );
};
