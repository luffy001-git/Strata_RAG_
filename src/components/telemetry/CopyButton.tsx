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

  // Standardized button geometry: compact toolbar h-8 px-3 rounded-lg; primary/secondary h-9 px-3.5 rounded-lg
  const sizeClass =
    size === 'xs'
      ? 'h-8 px-3 text-xs gap-1.5 rounded-lg'
      : 'h-9 px-3.5 text-xs gap-2 rounded-lg';

  const variantClass =
    variant === 'primary'
      ? 'bg-[#6366F1] text-white border border-[#4F46E5] hover:bg-[#4F46E5] shadow-[0_1px_2px_rgba(99,102,241,0.25)]'
      : variant === 'ghost'
        ? 'text-[#57534E] hover:text-[#1C1917] hover:bg-[#F4F2ED] dark:text-zinc-400 dark:hover:text-zinc-100 dark:hover:bg-white/[0.06]'
        : 'border border-[#E7E5E4] bg-white text-[#1C1917] shadow-[0_1px_2px_rgba(28,25,23,0.03)] hover:border-[#C7D2FE] hover:bg-[#EEF2FF]/60 hover:text-[#4338CA] dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-zinc-200 dark:hover:border-indigo-400/40 dark:hover:bg-indigo-500/10';

  return (
    <button
      type="button"
      onClick={(e) => void handleCopy(e)}
      aria-label={ariaLabel ?? label}
      className={`inline-flex shrink-0 cursor-pointer items-center justify-center font-medium whitespace-nowrap transition-all duration-150 active:scale-[0.98] ${sizeClass} ${variantClass} ${className}`}
    >
      <span className="relative flex h-3.5 w-3.5 items-center justify-center">
        <Check
          className={`absolute h-3.5 w-3.5 transition-all duration-150 ${
            variant === 'primary' ? 'text-white' : 'text-[#10B981]'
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
