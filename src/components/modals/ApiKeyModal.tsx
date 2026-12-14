import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  RotateCcw,
  ShieldCheck,
  X,
} from 'lucide-react';
import {
  clearCustomApiKey,
  saveCustomApiKey,
  type ApiKeyStatus,
} from '../../infrastructure/api/geminiClient';

interface ApiKeyModalProps {
  open: boolean;
  status: ApiKeyStatus;
  onClose: () => void;
  onStatusChange: (nextStatus: ApiKeyStatus) => void;
}

export const ApiKeyModal: React.FC<ApiKeyModalProps> = ({
  open,
  status,
  onClose,
  onStatusChange,
}) => {
  const [inputKey, setInputKey] = useState('');
  const [showKey, setShowKey] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setErrorMsg(null);
    setSuccessMsg(null);
    setShowKey(false);
    const timer = window.setTimeout(() => inputRef.current?.focus(), 20);
    return () => window.clearTimeout(timer);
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

  if (!open) return null;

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

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-labelledby="api-key-modal-title"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <div className="w-full max-w-md border border-zinc-200 bg-white shadow-2xl dark:border-zinc-800 dark:bg-[#111113]">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-zinc-700 dark:text-zinc-300" aria-hidden="true" />
            <h2
              id="api-key-modal-title"
              className="text-xs font-semibold tracking-tight text-zinc-950 dark:text-zinc-50"
            >
              Gemini API Key
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={busy}
            aria-label="Close API key settings"
            className="p-1 text-zinc-500 transition-colors hover:text-zinc-900 disabled:opacity-40 dark:hover:text-zinc-100"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="space-y-4 p-4">
          {/* Active Credential Status */}
          <div className="border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-800 dark:bg-[#09090B]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                Active Key Mode
              </span>
              {status.mode === 'custom' ? (
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Custom ({status.customKeyHint ?? 'active'})
                </span>
              ) : status.mode === 'server_default' ? (
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-zinc-700 dark:text-zinc-300">
                  <ShieldCheck className="h-3.5 w-3.5 text-zinc-500" aria-hidden="true" />
                  Server Default
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-amber-600 dark:text-amber-400">
                  <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
                  Not Configured
                </span>
              )}
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-zinc-600 dark:text-zinc-400">
              {status.mode === 'custom'
                ? 'All embeddings, reranking, grounded generation, and eval judge calls currently route through your custom key.'
                : status.mode === 'server_default'
                  ? 'Requests currently use the server default key. Paste your own Gemini API key below to switch at any time.'
                  : 'Enter a valid Gemini API key to activate document indexing, reranking, grounded QA, and evaluations.'}
            </p>
          </div>

          {/* Key Entry Form */}
          <form onSubmit={handleSubmit} className="space-y-3">
            <div>
              <label
                htmlFor="gemini-api-key-input"
                className="mb-1.5 block text-xs font-medium text-zinc-700 dark:text-zinc-300"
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
                  className="w-full border border-zinc-300 bg-white py-2 pr-9 pl-3 font-mono text-xs text-zinc-950 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none disabled:opacity-60 dark:border-zinc-700 dark:bg-[#09090B] dark:text-zinc-100 dark:placeholder:text-zinc-600 dark:focus:border-zinc-400"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((prev) => !prev)}
                  aria-label={showKey ? 'Hide API key' : 'Show API key'}
                  disabled={busy}
                  className="absolute right-2 p-1 text-zinc-500 transition-colors hover:text-zinc-900 dark:hover:text-zinc-200"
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
                className="flex items-start gap-2 border border-red-500/40 bg-red-500/10 p-2.5 text-xs text-red-700 dark:text-red-300"
              >
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{errorMsg}</span>
              </div>
            )}

            {successMsg && (
              <div
                role="status"
                className="flex items-start gap-2 border border-emerald-500/40 bg-emerald-500/10 p-2.5 text-xs text-emerald-700 dark:text-emerald-300"
              >
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{successMsg}</span>
              </div>
            )}

            <div className="flex items-center justify-between gap-2 pt-1">
              {status.mode === 'custom' ? (
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={busy}
                  className="inline-flex items-center gap-1.5 border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 transition-colors hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:bg-[#18181B] dark:text-zinc-300 dark:hover:bg-zinc-800"
                >
                  {clearing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {status.hasServerDefault ? 'Revert to Default' : 'Remove Key'}
                </button>
              ) : (
                <span />
              )}

              <button
                type="submit"
                disabled={busy || inputKey.trim().length === 0}
                className="inline-flex items-center gap-1.5 bg-zinc-900 px-3.5 py-1.5 text-xs font-medium text-white transition-colors hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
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

          <p className="border-t border-zinc-200 pt-3 text-[11px] leading-relaxed text-zinc-500 dark:border-zinc-800">
            Keys are verified server-side and kept in server session memory — never stored in
            browser localStorage or sent to third-party origins.
          </p>
        </div>
      </div>
    </div>
  );
};
