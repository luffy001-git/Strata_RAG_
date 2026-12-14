import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import type { ParsedPage } from '../../domain/schemas';
import {
  detectSourceType,
  extractHeadingsFromText,
  parseNonPdfBuffer,
  type ParseResult,
} from './textExtractors';

export {
  detectSourceType,
  extractTextFromCsv,
  extractTextFromHtml,
  extractTextFromJsonOrJsonl,
  extractTextFromRtf,
  parseDocxBuffer,
  parseNonPdfBuffer,
  parsePlainOrMarkdown,
  SUPPORTED_FORMAT_SUMMARY,
  type ParseResult,
} from './textExtractors';

// Configure local Vite-bundled PDF.js worker to guarantee zero CORS failures in browser/iframe environments.
if (typeof window !== 'undefined' && pdfjsLib.GlobalWorkerOptions) {
  pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
}

export interface PageParseCallback {
  (currentPage: number, totalPages: number): void;
}

interface PdfTextItemLike {
  str?: string;
  hasEOL?: boolean;
  transform?: number[];
}

export async function parsePdfBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  onPageProgress?: PageParseCallback,
  signal?: AbortSignal
): Promise<ParseResult> {
  const uint8 = new Uint8Array(buffer);
  const loadingTask = pdfjsLib.getDocument({
    data: uint8,
    useSystemFonts: true,
  });

  const pdfDoc = await loadingTask.promise;
  const totalPages = pdfDoc.numPages;
  const pages: ParsedPage[] = [];

  for (let pageNum = 1; pageNum <= totalPages; pageNum++) {
    if (signal?.aborted) {
      await loadingTask.destroy();
      throw new DOMException('PDF parsing cancelled by user.', 'AbortError');
    }

    const page = await pdfDoc.getPage(pageNum);
    const textContent = await page.getTextContent();

    let pageText = '';
    let lastY: number | null = null;

    for (const rawItem of textContent.items) {
      const item = rawItem as PdfTextItemLike;
      if (typeof item.str !== 'string') continue;

      const currentY = Array.isArray(item.transform) ? item.transform[5] : null;
      if (lastY !== null && currentY !== null && Math.abs(currentY - lastY) > 12) {
        pageText += '\n';
      } else if (pageText.length > 0 && !pageText.endsWith('\n') && !pageText.endsWith(' ')) {
        pageText += ' ';
      }

      pageText += item.str;
      if (item.hasEOL) {
        pageText += '\n';
      }
      if (currentY !== null) {
        lastY = currentY;
      }
    }

    const cleaned = pageText
      .replace(/[ \t]+\n/g, '\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();

    pages.push({
      pageNumber: pageNum,
      text: cleaned || `[Page ${pageNum}: no extractable text layer]`,
      headings: extractHeadingsFromText(cleaned),
    });

    onPageProgress?.(pageNum, totalPages);
  }

  await loadingTask.destroy();

  const nonEmptyPages = pages.filter((p) => p.text.trim().length > 0);
  if (nonEmptyPages.length === 0) {
    throw new Error(`PDF "${fileName}" yielded no extractable text.`);
  }

  const title = nonEmptyPages[0]?.headings[0] || fileName.replace(/\.pdf$/i, '');
  return {
    title,
    sourceType: 'pdf',
    pages: nonEmptyPages,
  };
}

export async function parseDocumentFile(
  file: File,
  onPageProgress?: PageParseCallback,
  signal?: AbortSignal
): Promise<{ result: ParseResult; buffer: ArrayBuffer }> {
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const sourceType = detectSourceType(file.name, file.type);

  const isPdfMagic =
    bytes.length >= 5 &&
    bytes[0] === 0x25 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x44 &&
    bytes[3] === 0x46 &&
    bytes[4] === 0x2d;

  if (sourceType === 'pdf' || isPdfMagic) {
    const result = await parsePdfBuffer(buffer, file.name, onPageProgress, signal);
    return { result, buffer };
  }

  const result = await parseNonPdfBuffer(buffer, file.name, file.type);
  onPageProgress?.(result.pages.length, result.pages.length);
  return { result, buffer };
}

