import type { Chunk, ChunkingStrategy, ParsedPage } from '../../domain/schemas';
import { cosineSimilarity } from './vector';

export interface ChunkerOptions {
  documentId: string;
  strategy: ChunkingStrategy;
  chunkSize: number;
  chunkOverlap: number;
  semanticDropThreshold?: number;
}

export type DraftChunk = Omit<Chunk, 'embedding' | 'createdAt'>;

export function estimateTokenCount(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  // Standard ~4 chars/token heuristic blended with word/punctuation boundary count
  const wordCount = trimmed.split(/\s+/).filter(Boolean).length;
  const charEstimate = Math.ceil(trimmed.length / 4);
  return Math.max(1, Math.round((wordCount * 1.3 + charEstimate) / 2));
}

function findBestBreakPoint(text: string, targetEnd: number, minEnd: number): number {
  if (targetEnd >= text.length) return text.length;
  const windowText = text.slice(minEnd, targetEnd);
  const paragraphBreak = windowText.lastIndexOf('\n\n');
  if (paragraphBreak !== -1) return minEnd + paragraphBreak + 2;
  const sentenceBreak = Math.max(
    windowText.lastIndexOf('. '),
    windowText.lastIndexOf('? '),
    windowText.lastIndexOf('! '),
    windowText.lastIndexOf('\n')
  );
  if (sentenceBreak !== -1) return minEnd + sentenceBreak + 1;
  const spaceBreak = windowText.lastIndexOf(' ');
  if (spaceBreak !== -1) return minEnd + spaceBreak + 1;
  return targetEnd;
}

function detectActiveHeading(text: string, fallback: string): string {
  const lines = text.split('\n');
  let latest = fallback;
  for (const raw of lines) {
    const line = raw.trim();
    const md = /^#{1,4}\s+(.+)$/.exec(line);
    if (md?.[1]) {
      latest = md[1].trim();
      continue;
    }
    const numbered = /^(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80})$/.exec(line);
    if (numbered?.[1] && !line.endsWith('.')) {
      latest = numbered[1].trim();
    }
  }
  return latest;
}

export function chunkFixedSize(pages: ParsedPage[], options: ChunkerOptions): DraftChunk[] {
  const chunks: DraftChunk[] = [];
  const size = Math.max(128, options.chunkSize);
  const overlap = Math.min(Math.max(0, options.chunkOverlap), Math.floor(size * 0.6));

  let globalChunkIndex = 0;
  let activeHeader = '';

  for (const page of pages) {
    const content = page.text.trim();
    if (!content) continue;
    if (page.headings[0]) {
      activeHeader = page.headings[0];
    } else if (!activeHeader || /^Page \d+$/.test(activeHeader)) {
      activeHeader = `Page ${page.pageNumber}`;
    }

    let cursor = 0;
    let prevEnd = 0;

    while (cursor < content.length) {
      const targetEnd = Math.min(content.length, cursor + size);
      const minEnd = Math.min(content.length, cursor + Math.floor(size * 0.65));
      const end = targetEnd < content.length ? findBestBreakPoint(content, targetEnd, minEnd) : content.length;

      const slice = content.slice(cursor, end).trim();
      if (slice.length > 0) {
        activeHeader = detectActiveHeading(slice, activeHeader);
        const actualStart = content.indexOf(slice, cursor);
        const charStart = actualStart >= 0 ? actualStart : cursor;
        const charEnd = charStart + slice.length;

        const overlapLength = prevEnd > charStart ? Math.min(prevEnd - charStart, slice.length) : 0;

        chunks.push({
          id: `${options.documentId}_chk_${String(globalChunkIndex).padStart(4, '0')}`,
          documentId: options.documentId,
          chunkIndex: globalChunkIndex,
          pageNumber: page.pageNumber,
          sectionHeader: activeHeader,
          content: slice,
          tokenCount: estimateTokenCount(slice),
          charStart,
          charEnd,
          overlapStart: 0,
          overlapEnd: overlapLength,
          strategy: 'fixed',
        });

        globalChunkIndex += 1;
        prevEnd = charEnd;
      }

      if (end >= content.length) break;
      const nextCursor = Math.max(cursor + 1, end - overlap);
      cursor = nextCursor;
    }
  }

  return chunks;
}

interface StructuralBlock {
  pageNumber: number;
  sectionHeader: string;
  text: string;
  charStart: number;
  charEnd: number;
}

function extractStructuralBlocks(pages: ParsedPage[]): StructuralBlock[] {
  const blocks: StructuralBlock[] = [];
  let currentHeading = 'Introduction';

  for (const page of pages) {
    const text = page.text.trim();
    if (!text) continue;

    // Split on double newlines or markdown heading boundaries
    const rawParts = text.split(/\n{2,}|(?=\n#{1,4}\s+)/);
    let searchCursor = 0;

    for (const rawPart of rawParts) {
      const part = rawPart.trim();
      if (!part) continue;

      const foundIdx = text.indexOf(part, searchCursor);
      const charStart = foundIdx >= 0 ? foundIdx : searchCursor;
      const charEnd = charStart + part.length;
      searchCursor = charEnd;

      const headingMatch = /^#{1,4}\s+(.+)$/m.exec(part);
      if (headingMatch?.[1]) {
        currentHeading = headingMatch[1].trim();
      } else {
        const firstLine = part.split('\n')[0]?.trim() ?? '';
        const numbered = /^(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80})$/.exec(firstLine);
        if (numbered?.[1] && !firstLine.endsWith('.')) {
          currentHeading = numbered[1].trim();
        }
      }

      blocks.push({
        pageNumber: page.pageNumber,
        sectionHeader: currentHeading,
        text: part,
        charStart,
        charEnd,
      });
    }
  }

  return blocks;
}

function splitOversizedBlock(block: StructuralBlock, maxChars: number, overlap: number): StructuralBlock[] {
  if (block.text.length <= maxChars) return [block];
  const results: StructuralBlock[] = [];
  let cursor = 0;
  while (cursor < block.text.length) {
    const targetEnd = Math.min(block.text.length, cursor + maxChars);
    const minEnd = Math.min(block.text.length, cursor + Math.floor(maxChars * 0.6));
    const end =
      targetEnd < block.text.length
        ? findBestBreakPoint(block.text, targetEnd, minEnd)
        : block.text.length;
    const segment = block.text.slice(cursor, end).trim();
    if (segment) {
      results.push({
        pageNumber: block.pageNumber,
        sectionHeader: block.sectionHeader,
        text: segment,
        charStart: block.charStart + cursor,
        charEnd: block.charStart + end,
      });
    }
    if (end >= block.text.length) break;
    cursor = Math.max(cursor + 1, end - Math.min(overlap, Math.floor(maxChars * 0.4)));
  }
  return results;
}

export async function chunkSemanticStructureAware(
  pages: ParsedPage[],
  options: ChunkerOptions,
  embedSegments?: (texts: string[]) => Promise<number[][]>
): Promise<DraftChunk[]> {
  const maxChars = Math.max(200, options.chunkSize);
  const overlapChars = Math.min(Math.max(0, options.chunkOverlap), Math.floor(maxChars * 0.4));
  const dropThreshold = options.semanticDropThreshold ?? 0.72;

  const rawBlocks = extractStructuralBlocks(pages);
  const atomicBlocks: StructuralBlock[] = [];
  for (const b of rawBlocks) {
    atomicBlocks.push(...splitOversizedBlock(b, maxChars, overlapChars));
  }

  // Optional embedding-similarity drop detection between consecutive blocks in the same section
  let blockEmbeddings: number[][] | null = null;
  if (embedSegments && atomicBlocks.length > 1 && atomicBlocks.length <= 64) {
    try {
      blockEmbeddings = await embedSegments(atomicBlocks.map((b) => b.text));
    } catch {
      // Fall back cleanly to pure structural splitting if segment embedding is unavailable
      blockEmbeddings = null;
    }
  }

  const grouped: StructuralBlock[][] = [];
  let currentGroup: StructuralBlock[] = [];
  let currentLength = 0;

  for (let i = 0; i < atomicBlocks.length; i++) {
    const block = atomicBlocks[i];
    const prevBlock = currentGroup[currentGroup.length - 1];

    const headingChanged = prevBlock && prevBlock.sectionHeader !== block.sectionHeader;
    const pageChanged = prevBlock && prevBlock.pageNumber !== block.pageNumber;
    const wouldOverflow = currentLength + block.text.length + 2 > maxChars;

    let semanticDrop = false;
    if (
      blockEmbeddings &&
      prevBlock &&
      i > 0 &&
      blockEmbeddings[i - 1]?.length &&
      blockEmbeddings[i]?.length &&
      currentLength >= Math.floor(maxChars * 0.35)
    ) {
      const sim = cosineSimilarity(blockEmbeddings[i - 1], blockEmbeddings[i]);
      if (sim < dropThreshold) {
        semanticDrop = true;
      }
    }

    if (currentGroup.length > 0 && (headingChanged || pageChanged || wouldOverflow || semanticDrop)) {
      grouped.push(currentGroup);
      currentGroup = [block];
      currentLength = block.text.length;
    } else {
      currentGroup.push(block);
      currentLength += block.text.length + 2;
    }
  }

  if (currentGroup.length > 0) {
    grouped.push(currentGroup);
  }

  const chunks: DraftChunk[] = [];
  let prevTailText = '';

  for (let idx = 0; idx < grouped.length; idx++) {
    const group = grouped[idx];
    const first = group[0];
    const last = group[group.length - 1];
    const baseText = group.map((g) => g.text).join('\n\n').trim();

    let finalText = baseText;
    let overlapEnd = 0;

    // Prepend controlled overlap tail from previous chunk when staying within the same section
    const prevChunk = chunks[chunks.length - 1];
    if (
      overlapChars > 0 &&
      prevTailText.length > 0 &&
      prevChunk &&
      prevChunk.sectionHeader === first.sectionHeader &&
      prevChunk.pageNumber === first.pageNumber
    ) {
      const prefix = `${prevTailText} `;
      finalText = `${prefix}${baseText}`;
      overlapEnd = prefix.length;
    }

    chunks.push({
      id: `${options.documentId}_chk_${String(idx).padStart(4, '0')}`,
      documentId: options.documentId,
      chunkIndex: idx,
      pageNumber: first.pageNumber,
      sectionHeader: first.sectionHeader,
      content: finalText,
      tokenCount: estimateTokenCount(finalText),
      charStart: first.charStart,
      charEnd: last.charEnd,
      overlapStart: 0,
      overlapEnd,
      strategy: 'semantic',
    });

    if (overlapChars > 0 && baseText.length > overlapChars) {
      const rawTail = baseText.slice(baseText.length - overlapChars);
      const firstSpace = rawTail.indexOf(' ');
      prevTailText = firstSpace > 0 ? rawTail.slice(firstSpace + 1).trim() : rawTail.trim();
    } else {
      prevTailText = '';
    }
  }

  return chunks;
}

export async function runChunker(
  pages: ParsedPage[],
  options: ChunkerOptions,
  embedSegments?: (texts: string[]) => Promise<number[][]>
): Promise<DraftChunk[]> {
  if (options.strategy === 'fixed') {
    return chunkFixedSize(pages, options);
  }
  return chunkSemanticStructureAware(pages, options, embedSegments);
}
