import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface CopyButtonProps {
  text: string;
  label?: string;
  copiedLabel?: string;
  ariaLabel?: string;
  variant?: 'default' | 'primary' | 'ghost';
  size?: 'xs' | 'sm';
  className?: string;
}

export function CopyButton({
  text,
  label = 'Copy',
  copiedLabel = 'Copied',
  ariaLabel,
  variant = 'default',
  size = 'sm',
  className = '',
}: CopyButtonProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async (e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored if clipboard blocked in headless context
    }
  };

  const sizeClass =
    size === 'xs'
      ? 'px-2 py-1 text-[11px] gap-1.5 rounded-md'
      : 'px-3 py-1.5 text-xs gap-1.5 rounded-lg';

  const variantClass =
    variant === 'primary'
      ? 'bg-amber-500 text-zinc-950 font-medium hover:bg-amber-400 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.28)]'
      : variant === 'ghost'
        ? 'text-zinc-500 hover:text-zinc-900 hover:bg-zinc-200/60 dark:text-zinc-400 dark:hover:text-zinc-100 dark:hover:bg-white/[0.06]'
        : 'border border-[#E6E4DD] bg-white text-zinc-700 hover:border-zinc-300 hover:bg-zinc-50 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-200 dark:hover:border-white/[0.16] dark:hover:bg-white/[0.08]';

  return (
    <button
      type="button"
      onClick={(e) => void handleCopy(e)}
      aria-label={ariaLabel ?? label}
      className={`inline-flex shrink-0 cursor-pointer items-center font-medium whitespace-nowrap transition-all duration-150 active:scale-[0.98] ${sizeClass} ${variantClass} ${className}`}
    >
      <span className="relative flex h-3.5 w-3.5 items-center justify-center">
        <Check
          className={`absolute h-3.5 w-3.5 transition-all duration-150 ${
            variant === 'primary' ? 'text-zinc-950' : 'text-emerald-500 dark:text-emerald-400'
          } ${copied ? 'scale-100 opacity-100' : 'scale-50 opacity-0'}`}
          aria-hidden="true"
        />
        <Copy
          className={`absolute h-3.5 w-3.5 transition-all duration-150 ${
            copied ? 'scale-50 opacity-0' : 'scale-100 opacity-100'
          }`}
          aria-hidden="true"
        />
      </span>
      {label && <span>{copied ? copiedLabel : label}</span>}
    </button>
  );
}
