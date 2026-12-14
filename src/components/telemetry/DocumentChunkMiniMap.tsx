import React, { useMemo, useState } from 'react';
import type { Chunk } from '../../domain/schemas';

interface DocumentChunkMiniMapProps {
  chunks: Chunk[];
  filteredIds: Set<string>;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
}

export function DocumentChunkMiniMap({
  chunks,
  filteredIds,
  selectedChunkId,
  onSelectChunk,
}: DocumentChunkMiniMapProps) {
  const [hoveredChunk, setHoveredChunk] = useState<Chunk | null>(null);

  const totalTokens = useMemo(
    () => chunks.reduce((sum, c) => sum + Math.max(1, c.tokenCount), 0),
    [chunks]
  );

  if (chunks.length === 0) return null;

  const activeInfo = hoveredChunk ?? chunks.find((c) => c.id === selectedChunkId) ?? chunks[0];
  const overlapChars = activeInfo ? Math.max(0, activeInfo.overlapEnd - activeInfo.overlapStart) : 0;

  return (
    <div className="glass-panel rounded-xl p-3.5">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs">
          <span className="font-medium text-zinc-800 dark:text-zinc-200">
            Document Chunk Mini-Map
          </span>
          <span className="font-mono text-[11px] tabular-nums text-zinc-500">
            {chunks.length} blocks · {totalTokens.toLocaleString()} tok
          </span>
        </div>

        {activeInfo && (
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
            <span className="font-medium text-amber-600 dark:text-amber-400">
              #{String(activeInfo.chunkIndex + 1).padStart(2, '0')}
            </span>
            <span aria-hidden="true">·</span>
            <span>p.{activeInfo.pageNumber}</span>
            <span aria-hidden="true">·</span>
            <span>{activeInfo.tokenCount} tok</span>
            {overlapChars > 0 && (
              <span className="rounded-full border border-amber-500/35 bg-amber-500/12 px-2 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-300">
                Overlap: {overlapChars} chars
              </span>
            )}
          </div>
        )}
      </div>

      {/* Interactive distribution blocks */}
      <div
        className="flex h-7 w-full items-stretch gap-[2px] overflow-hidden rounded-lg bg-zinc-200/70 p-1 dark:bg-black/40"
        role="listbox"
        aria-label="Document chunk distribution mini-map"
      >
        {chunks.map((chunk) => {
          const isSelected = chunk.id === selectedChunkId;
          const isMatch = filteredIds.has(chunk.id);
          const hasOverlap = chunk.overlapEnd > chunk.overlapStart;
          const weight = Math.max(1, chunk.tokenCount);

          return (
            <button
              key={chunk.id}
              type="button"
              role="option"
              aria-selected={isSelected}
              aria-label={`Jump to chunk ${chunk.chunkIndex + 1} on page ${chunk.pageNumber}, ${chunk.tokenCount} tokens`}
              onClick={() => onSelectChunk(chunk.id)}
              onMouseEnter={() => setHoveredChunk(chunk)}
              onMouseLeave={() => setHoveredChunk(null)}
              style={{ flexGrow: weight, flexBasis: '4px' }}
              className={`relative min-w-[3px] cursor-pointer rounded-[3px] transition-all duration-150 focus-visible:outline-2 focus-visible:outline-amber-500 ${
                isSelected
                  ? 'bg-amber-500 shadow-[0_0_10px_rgba(245,158,11,0.45)]'
                  : !isMatch
                    ? 'bg-zinc-300/40 opacity-30 dark:bg-white/[0.04]'
                    : hasOverlap
                      ? 'bg-zinc-400/70 hover:bg-amber-400/80 dark:bg-zinc-600/80 dark:hover:bg-amber-400/80'
                      : 'bg-zinc-300 hover:bg-amber-400/80 dark:bg-zinc-700/80 dark:hover:bg-amber-400/80'
              }`}
            >
              {hasOverlap && !isSelected && isMatch && (
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-y-0 left-0 w-[2px] rounded-l-[3px] bg-amber-500/80"
                />
              )}
            </button>
          );
        })}
      </div>

      <div className="mt-2 flex items-center justify-between font-mono text-[10px] text-zinc-500">
        <span>Click any block to inspect chunk boundaries</span>
        <span className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-[2px] bg-amber-500" aria-hidden="true" />
            Selected / Overlap seam
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-[2px] bg-zinc-400 dark:bg-zinc-600" aria-hidden="true" />
            Chunk span (width = tokens)
          </span>
        </span>
      </div>
    </div>
  );
}
