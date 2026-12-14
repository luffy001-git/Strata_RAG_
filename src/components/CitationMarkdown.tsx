import React, { useMemo, useRef, useState } from 'react';
import type { RetrievedChunk } from '../domain/schemas';
import { clampTooltipPosition } from './telemetry/traceChartMath';

interface CitationMarkdownProps {
  content: string;
  chunks: RetrievedChunk[];
  activeCitationIndex: number | null;
  onCitationHover: (citationIndex: number | null) => void;
  onCitationClick: (citationIndex: number) => void;
}

interface CitationPillProps {
  citationNum: number;
  matchedChunk: RetrievedChunk | undefined;
  isActive: boolean;
  onHover: (citationIndex: number | null) => void;
  onClick: (citationIndex: number) => void;
}

function CitationPillWithPreview({
  citationNum,
  matchedChunk,
  isActive,
  onHover,
  onClick,
}: CitationPillProps) {
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const [tooltipPos, setTooltipPos] = useState<{ left: number; top: number } | null>(null);

  const openPreview = () => {
    onHover(citationNum);
    const rect = btnRef.current?.getBoundingClientRect();
    if (rect) {
      const coords = clampTooltipPosition(
        rect.right,
        rect.top + rect.height / 2,
        288,
        142,
        window.innerWidth,
        window.innerHeight
      );
      setTooltipPos({ left: coords.left, top: coords.top });
    }
  };

  const closePreview = () => {
    setTooltipPos(null);
    onHover(null);
  };

  const score = matchedChunk?.effectiveScore ?? 0;
  const scoreBadgeClass =
    score >= 0.7
      ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#047857]'
      : score >= 0.45
        ? 'border-[#C7D2FE] bg-[#EEF2FF] text-[#4338CA]'
        : 'border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C]';

  return (
    <span className="relative mx-0.5 inline-block align-baseline">
      <button
        ref={btnRef}
        type="button"
        onMouseEnter={openPreview}
        onMouseLeave={closePreview}
        onFocus={openPreview}
        onBlur={closePreview}
        onClick={() => onClick(citationNum)}
        aria-label={`Inspect citation ${citationNum}${matchedChunk ? ` from page ${matchedChunk.pageNumber}` : ''}`}
        className={`inline-flex cursor-pointer items-center rounded-md border px-1.5 py-[1px] font-mono text-[11px] font-semibold tabular-nums transition-all duration-150 ${
          isActive
            ? 'border-[#F97316] bg-[#F97316] text-white shadow-[0_1px_4px_rgba(249,115,22,0.3)]'
            : matchedChunk
              ? 'border-[#FED7AA] bg-[#FFF7ED] text-[#C2410C] hover:border-[#F97316] hover:bg-[#FFEDD5] dark:border-orange-400/35 dark:bg-orange-500/15 dark:text-orange-300 dark:hover:border-orange-400'
              : 'border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C] dark:border-rose-500/40 dark:bg-rose-500/15 dark:text-rose-300'
        }`}
      >
        [{citationNum}]
      </button>

      {/* Viewport-Clamped Floating Preview Card */}
      {tooltipPos && matchedChunk && (
        <span
          role="tooltip"
          style={{ left: tooltipPos.left, top: tooltipPos.top }}
          className="pointer-events-none fixed z-50 block w-72 rounded-xl border border-[#E7E5E4] bg-white p-3.5 text-left shadow-[0_12px_32px_rgba(28,25,23,0.14)] dark:border-white/[0.12] dark:bg-[#18181F]"
        >
          <span className="flex items-center justify-between gap-2 border-b border-[#E7E5E4] pb-2 dark:border-white/[0.08]">
            <span className="truncate font-mono text-[11px] font-semibold text-[#1C1917] dark:text-zinc-100">
              [{citationNum}] p.{matchedChunk.pageNumber}
              {matchedChunk.sectionHeader ? ` · ${matchedChunk.sectionHeader}` : ''}
            </span>
            <span
              className={`shrink-0 rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums ${scoreBadgeClass}`}
            >
              {score.toFixed(3)}
            </span>
          </span>
          <span className="mt-2 block line-clamp-3 font-mono text-[11px] leading-relaxed text-[#57534E] dark:text-zinc-300">
            {matchedChunk.content}
          </span>
          <span className="mt-2 block font-mono text-[10px] font-medium text-[#C2410C] dark:text-orange-300">
            Click to jump to chunk in Trace Inspector
          </span>
        </span>
      )}
    </span>
  );
}

function renderInlineTokens(
  text: string,
  chunkMap: ReadonlyMap<number, RetrievedChunk>,
  activeCitationIndex: number | null,
  onCitationHover: (citationIndex: number | null) => void,
  onCitationClick: (citationIndex: number) => void,
  keyPrefix: string
): React.ReactNode[] {
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*|\[\d+\])/g;
  const parts: React.ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null = tokenRegex.exec(text);
  let partIdx = 0;

  while (match !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }

    const token = match[0];
    if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code
          key={`${keyPrefix}-code-${partIdx}`}
          className="rounded-md border border-[#E7E5E4] bg-[#F4F2ED] px-1.5 py-0.5 font-mono text-[0.84em] text-[#1C1917] dark:border-white/[0.08] dark:bg-white/[0.06] dark:text-zinc-100"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(
        <strong key={`${keyPrefix}-bold-${partIdx}`} className="font-semibold text-[#1C1917] dark:text-zinc-50">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.charCodeAt(0) === 91 && token.charCodeAt(token.length - 1) === 93) {
      const citationNum = Number.parseInt(token.slice(1, -1), 10);
      const matchedChunk = chunkMap.get(citationNum);
      const isActive = activeCitationIndex === citationNum;

      parts.push(
        <CitationPillWithPreview
          key={`${keyPrefix}-cit-${partIdx}`}
          citationNum={citationNum}
          matchedChunk={matchedChunk}
          isActive={isActive}
          onHover={onCitationHover}
          onClick={onCitationClick}
        />
      );
    }

    lastIndex = match.index + token.length;
    partIdx += 1;
    match = tokenRegex.exec(text);
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }

  return parts;
}

export const CitationMarkdown = React.memo(function CitationMarkdown({
  content,
  chunks,
  activeCitationIndex,
  onCitationHover,
  onCitationClick,
}: CitationMarkdownProps) {
  const chunkMap = useMemo(() => {
    const map = new Map<number, RetrievedChunk>();
    for (let i = 0; i < chunks.length; i++) {
      map.set(chunks[i].citationIndex, chunks[i]);
    }
    return map;
  }, [chunks]);

  const blocks = useMemo(() => content.split(/\n{2,}/), [content]);

  return (
    <div className="space-y-3.5 text-[14.5px] leading-[1.68] text-[#1C1917] dark:text-zinc-200">
      {blocks.map((rawBlock, bIdx) => {
        const block = rawBlock.trim();
        if (!block) return null;

        if (block.startsWith('```')) {
          const lines = block.split('\n');
          const codeBody = lines.slice(1, lines[lines.length - 1]?.startsWith('```') ? -1 : undefined).join('\n');
          return (
            <pre
              key={`blk-${bIdx}`}
              className="studio-well overflow-x-auto rounded-lg p-3.5 font-mono text-xs leading-relaxed text-[#1C1917] dark:text-zinc-200"
            >
              <code>{codeBody}</code>
            </pre>
          );
        }

        const headingMatch = /^(#{1,3})\s+(.+)$/.exec(block);
        if (headingMatch) {
          return (
            <h4
              key={`blk-${bIdx}`}
              className="font-display pt-1 text-sm font-semibold tracking-tight text-[#1C1917] dark:text-zinc-50"
            >
              {renderInlineTokens(
                headingMatch[2],
                chunkMap,
                activeCitationIndex,
                onCitationHover,
                onCitationClick,
                `h-${bIdx}`
              )}
            </h4>
          );
        }

        const lines = block.split('\n');
        const isBulletList = lines.every((l) => /^\s*[-*•]\s+/.test(l));
        if (isBulletList) {
          return (
            <ul key={`blk-${bIdx}`} className="list-disc space-y-2 pl-5 marker:text-[#6366F1]">
              {lines.map((line, lIdx) => (
                <li key={`li-${bIdx}-${lIdx}`}>
                  {renderInlineTokens(
                    line.replace(/^\s*[-*•]\s+/, ''),
                    chunkMap,
                    activeCitationIndex,
                    onCitationHover,
                    onCitationClick,
                    `ul-${bIdx}-${lIdx}`
                  )}
                </li>
              ))}
            </ul>
          );
        }

        const isOrderedList = lines.every((l) => /^\s*\d+\.\s+/.test(l));
        if (isOrderedList) {
          return (
            <ol
              key={`blk-${bIdx}`}
              className="list-decimal space-y-2 pl-5 marker:font-mono marker:text-xs marker:text-[#6366F1]"
            >
              {lines.map((line, lIdx) => (
                <li key={`ol-${bIdx}-${lIdx}`}>
                  {renderInlineTokens(
                    line.replace(/^\s*\d+\.\s+/, ''),
                    chunkMap,
                    activeCitationIndex,
                    onCitationHover,
                    onCitationClick,
                    `ol-${bIdx}-${lIdx}`
                  )}
                </li>
              ))}
            </ol>
          );
        }

        return (
          <p key={`blk-${bIdx}`} className="whitespace-pre-wrap">
            {renderInlineTokens(
              block,
              chunkMap,
              activeCitationIndex,
              onCitationHover,
              onCitationClick,
              `p-${bIdx}`
            )}
          </p>
        );
      })}
    </div>
  );
});
