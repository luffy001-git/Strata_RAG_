import React, { useMemo, useState } from 'react';
import type { RetrievedChunk } from '../domain/schemas';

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
  const [hovered, setHovered] = useState(false);

  const handleEnter = () => {
    setHovered(true);
    onHover(citationNum);
  };

  const handleLeave = () => {
    setHovered(false);
    onHover(null);
  };

  const score = matchedChunk?.effectiveScore ?? 0;
  const scoreTone =
    score >= 0.7
      ? 'text-emerald-600 dark:text-emerald-400'
      : score >= 0.45
        ? 'text-amber-600 dark:text-amber-400'
        : 'text-rose-600 dark:text-rose-400';

  return (
    <span className="relative mx-0.5 inline-block align-baseline">
      <button
        type="button"
        onMouseEnter={handleEnter}
        onMouseLeave={handleLeave}
        onFocus={handleEnter}
        onBlur={handleLeave}
        onClick={() => onClick(citationNum)}
        aria-label={`Inspect citation ${citationNum}${matchedChunk ? ` from page ${matchedChunk.pageNumber}` : ''}`}
        className={`inline-flex cursor-pointer items-center rounded-md border px-1.5 py-[1px] font-mono text-[11px] font-semibold tabular-nums transition-all duration-150 ${
          isActive
            ? 'border-amber-500 bg-amber-500 text-zinc-950 shadow-[0_0_12px_rgba(245,158,11,0.35)]'
            : matchedChunk
              ? 'border-amber-500/40 bg-amber-500/12 text-amber-700 hover:border-amber-500 hover:bg-amber-500/20 dark:border-amber-400/35 dark:bg-amber-500/15 dark:text-amber-300 dark:hover:border-amber-400 dark:hover:bg-amber-500/25'
              : 'border-rose-500/50 bg-rose-500/10 text-rose-600 dark:text-rose-400'
        }`}
      >
        [{citationNum}]
      </button>

      {/* Instant Floating Frosted-Glass Preview Card */}
      {hovered && matchedChunk && (
        <span
          role="tooltip"
          className="pointer-events-none absolute bottom-full left-1/2 z-40 mb-2 block w-72 -translate-x-1/2 rounded-xl border border-[#E6E4DD] bg-white/95 p-3 text-left shadow-xl backdrop-blur-xl dark:border-white/[0.12] dark:bg-[#141419]/95 dark:shadow-[0_14px_36px_rgba(0,0,0,0.65),inset_0_1px_0_0_rgba(255,255,255,0.08)]"
        >
          <span className="flex items-center justify-between gap-2 border-b border-[#E6E4DD] pb-1.5 dark:border-white/[0.08]">
            <span className="truncate font-mono text-[11px] font-semibold text-zinc-900 dark:text-zinc-100">
              [{citationNum}] p.{matchedChunk.pageNumber}
              {matchedChunk.sectionHeader ? ` · ${matchedChunk.sectionHeader}` : ''}
            </span>
            <span className={`shrink-0 font-mono text-[11px] font-semibold tabular-nums ${scoreTone}`}>
              {score.toFixed(3)}
            </span>
          </span>
          <span className="mt-1.5 block line-clamp-3 font-mono text-[11px] leading-relaxed text-zinc-600 dark:text-zinc-300">
            {matchedChunk.content}
          </span>
          <span className="mt-1.5 block font-mono text-[10px] text-amber-600 dark:text-amber-400">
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
          className="rounded-md border border-[#E6E4DD] bg-[#F7F6F2] px-1.5 py-0.5 font-mono text-[0.84em] text-zinc-900 dark:border-white/[0.08] dark:bg-white/[0.06] dark:text-zinc-100"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(
        <strong key={`${keyPrefix}-bold-${partIdx}`} className="font-semibold text-zinc-950 dark:text-zinc-50">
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
    <div className="space-y-3.5 text-[14.5px] leading-[1.68] text-zinc-800 dark:text-zinc-200">
      {blocks.map((rawBlock, bIdx) => {
        const block = rawBlock.trim();
        if (!block) return null;

        if (block.startsWith('```')) {
          const lines = block.split('\n');
          const codeBody = lines.slice(1, lines[lines.length - 1]?.startsWith('```') ? -1 : undefined).join('\n');
          return (
            <pre
              key={`blk-${bIdx}`}
              className="inset-well overflow-x-auto rounded-lg p-3.5 font-mono text-xs leading-relaxed text-zinc-800 dark:text-zinc-200"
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
              className="font-display pt-1 text-sm font-semibold tracking-tight text-zinc-950 dark:text-zinc-50"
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
            <ul key={`blk-${bIdx}`} className="list-disc space-y-2 pl-5 marker:text-amber-500/70">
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
            <ol key={`blk-${bIdx}`} className="list-decimal space-y-2 pl-5 marker:font-mono marker:text-xs marker:text-amber-600 dark:marker:text-amber-400">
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
