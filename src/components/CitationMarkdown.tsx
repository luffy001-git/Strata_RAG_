import React, { useMemo } from 'react';
import type { RetrievedChunk } from '../domain/schemas';

interface CitationMarkdownProps {
  content: string;
  chunks: RetrievedChunk[];
  activeCitationIndex: number | null;
  onCitationHover: (citationIndex: number | null) => void;
  onCitationClick: (citationIndex: number) => void;
}

function renderInlineTokens(
  text: string,
  chunkMap: ReadonlyMap<number, RetrievedChunk>,
  activeCitationIndex: number | null,
  onCitationHover: (citationIndex: number | null) => void,
  onCitationClick: (citationIndex: number) => void,
  keyPrefix: string
): React.ReactNode[] {
  // Tokenize inline code (`...`), bold (**...**), and numeric citations ([1], [2])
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
          className="rounded-sm bg-zinc-100 px-1 py-0.5 font-mono text-[0.85em] text-zinc-900 dark:bg-zinc-800/90 dark:text-zinc-100"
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
        <button
          key={`${keyPrefix}-cit-${partIdx}`}
          type="button"
          onMouseEnter={() => onCitationHover(citationNum)}
          onMouseLeave={() => onCitationHover(null)}
          onClick={() => onCitationClick(citationNum)}
          title={
            matchedChunk
              ? `Chunk [${citationNum}] · Page ${matchedChunk.pageNumber} · ${matchedChunk.sectionHeader || matchedChunk.chunkId}`
              : `Citation [${citationNum}]`
          }
          aria-label={`Inspect citation ${citationNum}${matchedChunk ? ` from page ${matchedChunk.pageNumber}` : ''}`}
          className={`mx-0.5 inline-flex items-center rounded-sm border px-1 py-0 font-mono text-[11px] font-medium tabular-nums transition-colors ${
            isActive
              ? 'border-emerald-500 bg-emerald-500/20 text-emerald-700 dark:text-emerald-300'
              : matchedChunk
                ? 'border-zinc-300 bg-zinc-100 text-zinc-800 hover:border-emerald-500 hover:text-emerald-700 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:border-emerald-500/80 dark:hover:text-emerald-300'
                : 'border-red-400/60 bg-red-500/10 text-red-600 dark:text-red-400'
          }`}
        >
          [{citationNum}]
        </button>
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
    <div className="space-y-3 text-sm leading-relaxed text-zinc-800 dark:text-zinc-200">
      {blocks.map((rawBlock, bIdx) => {
        const block = rawBlock.trim();
        if (!block) return null;

        if (block.startsWith('```')) {
          const lines = block.split('\n');
          const codeBody = lines.slice(1, lines[lines.length - 1]?.startsWith('```') ? -1 : undefined).join('\n');
          return (
            <pre
              key={`blk-${bIdx}`}
              className="overflow-x-auto border border-zinc-200 bg-zinc-50 p-3 font-mono text-xs text-zinc-800 dark:border-zinc-800 dark:bg-[#09090B] dark:text-zinc-200"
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
              className="pt-1 text-sm font-semibold tracking-tight text-zinc-950 dark:text-zinc-50"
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
            <ul key={`blk-${bIdx}`} className="list-disc space-y-1.5 pl-5">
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
            <ol key={`blk-${bIdx}`} className="list-decimal space-y-1.5 pl-5">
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
