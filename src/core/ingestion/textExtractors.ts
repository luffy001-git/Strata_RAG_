import type { DocumentSourceType, ParsedPage } from '../../domain/schemas';

export interface ParseResult {
  title: string;
  sourceType: DocumentSourceType;
  pages: ParsedPage[];
}

export const SUPPORTED_FORMAT_SUMMARY =
  'PDF, DOCX, Markdown (.md), TXT, CSV/TSV, JSON/JSONL, HTML, XML, YAML, RTF, and source code files';

export const UNSUPPORTED_BINARY_EXTENSIONS = new Set([
  'png',
  'jpg',
  'jpeg',
  'gif',
  'webp',
  'bmp',
  'ico',
  'svgz',
  'mp3',
  'wav',
  'ogg',
  'flac',
  'mp4',
  'mov',
  'avi',
  'mkv',
  'webm',
  'exe',
  'dll',
  'so',
  'dylib',
  'bin',
  'dmg',
  'iso',
  'tar',
  'gz',
  '7z',
  'rar',
  'zip',
  'woff',
  'woff2',
  'ttf',
  'otf',
  'eot',
  'sqlite',
  'db',
]);

export function getFileExtension(fileName: string): string {
  const match = /\.([a-z0-9]+)$/i.exec(fileName.trim());
  return match ? match[1].toLowerCase() : '';
}

export function stripFileExtension(fileName: string): string {
  return fileName.replace(/\.[^./\\]+$/, '') || fileName;
}

export function extractHeadingsFromText(text: string): string[] {
  const headings: string[] = [];
  const lines = text.split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;
    const mdMatch = /^#{1,4}\s+(.+)$/.exec(line);
    if (mdMatch?.[1]) {
      headings.push(mdMatch[1].trim());
      continue;
    }
    const numberedMatch = /^(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80})$/.exec(line);
    if (numberedMatch?.[1] && !line.endsWith('.')) {
      headings.push(numberedMatch[1].trim());
    }
  }
  return headings;
}

export function decodeXmlEntities(text: string): string {
  return text
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&nbsp;/g, ' ')
    .replace(/&#x([0-9a-f]+);/gi, (_m, hex: string) => {
      const code = Number.parseInt(hex, 16);
      return Number.isFinite(code) ? String.fromCodePoint(code) : '';
    })
    .replace(/&#(\d+);/g, (_m, dec: string) => {
      const code = Number.parseInt(dec, 10);
      return Number.isFinite(code) ? String.fromCodePoint(code) : '';
    });
}

export function looksLikeBinaryBuffer(bytes: Uint8Array): boolean {
  const sampleLen = Math.min(bytes.length, 4096);
  if (sampleLen === 0) return false;
  let suspicious = 0;
  for (let i = 0; i < sampleLen; i++) {
    const b = bytes[i];
    if (b === 0) return true;
    if (b < 7 || (b > 14 && b < 32 && b !== 27)) {
      suspicious += 1;
    }
  }
  return suspicious / sampleLen > 0.15;
}

export function detectSourceType(fileName: string, mimeType?: string): DocumentSourceType {
  const ext = getFileExtension(fileName);
  if (ext === 'pdf' || mimeType === 'application/pdf') return 'pdf';
  if (
    ext === 'md' ||
    ext === 'markdown' ||
    ext === 'docx' ||
    ext === 'html' ||
    ext === 'htm' ||
    mimeType === 'text/markdown' ||
    mimeType === 'text/html'
  ) {
    return 'markdown';
  }
  return 'text';
}

export function parsePlainOrMarkdown(
  text: string,
  fileName: string,
  sourceType: 'markdown' | 'text'
): ParseResult {
  const normalized = text.replace(/\r\n/g, '\n').trim();
  if (!normalized) {
    throw new Error(`File "${fileName}" contains no readable text content.`);
  }

  const explicitPages = normalized.split(/\f|\n<!--\s*pagebreak\s*-->\n/i);
  const rawSegments: string[] = [];

  if (explicitPages.length > 1) {
    for (const seg of explicitPages) {
      if (seg.trim().length > 0) rawSegments.push(seg.trim());
    }
  } else if (normalized.length > 3200) {
    const blocks = normalized.split(/\n(?=#{1,2}\s)/);
    let current = '';
    for (const block of blocks) {
      if (current.length > 0 && current.length + block.length > 2800) {
        rawSegments.push(current.trim());
        current = block;
      } else {
        current = current ? `${current}\n\n${block}` : block;
      }
    }
    if (current.trim().length > 0) {
      rawSegments.push(current.trim());
    }
  } else {
    rawSegments.push(normalized);
  }

  const pages: ParsedPage[] = rawSegments.map((pageText, idx) => ({
    pageNumber: idx + 1,
    text: pageText,
    headings: extractHeadingsFromText(pageText),
  }));

  const firstHeading = pages[0]?.headings[0];
  const title = firstHeading || stripFileExtension(fileName);

  return { title, sourceType, pages };
}

export function extractTextFromHtml(html: string): string {
  const withoutScripts = html
    .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '\n')
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, '\n')
    .replace(/<noscript\b[^>]*>[\s\S]*?<\/noscript>/gi, '\n')
    .replace(/<!--[\s\S]*?-->/g, '');

  const withHeadings = withoutScripts
    .replace(/<h1\b[^>]*>([\s\S]*?)<\/h1>/gi, '\n# $1\n')
    .replace(/<h2\b[^>]*>([\s\S]*?)<\/h2>/gi, '\n## $1\n')
    .replace(/<h3\b[^>]*>([\s\S]*?)<\/h3>/gi, '\n### $1\n')
    .replace(/<h4\b[^>]*>([\s\S]*?)<\/h4>/gi, '\n#### $1\n')
    .replace(/<li\b[^>]*>([\s\S]*?)<\/li>/gi, '\n- $1')
    .replace(/<\/(?:p|div|section|article|tr|blockquote|pre|header|footer|aside|dt|dd)>/gi, '\n\n')
    .replace(/<(?:br|hr)\s*\/?>/gi, '\n')
    .replace(/<\/(?:td|th)>/gi, ' | ');

  const stripped = decodeXmlEntities(withHeadings.replace(/<[^>]+>/g, ''));
  return stripped
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function parseDelimitedLine(line: string, delimiter: ',' | '\t'): string[] {
  const cells: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      cells.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

export function extractTextFromCsv(raw: string, fileName: string, delimiter: ',' | '\t' = ','): string {
  const lines = raw
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length === 0) return '';
  const headers = parseDelimitedLine(lines[0], delimiter);
  const title = stripFileExtension(fileName);

  if (lines.length === 1) {
    return `# ${title}\n\nColumns: ${headers.join(', ')}`;
  }

  const rows: string[] = [`# ${title}\n\nColumns: ${headers.join(', ')}`];
  for (let r = 1; r < lines.length; r++) {
    const values = parseDelimitedLine(lines[r], delimiter);
    const pairs = headers
      .map((h, idx) => `${h || `Col ${idx + 1}`}: ${values[idx] ?? ''}`)
      .filter((pair) => !pair.endsWith(': '));
    if (pairs.length > 0) {
      rows.push(`Row ${r}: ${pairs.join(' | ')}`);
    }
  }
  return rows.join('\n\n');
}

export function extractTextFromJsonOrJsonl(raw: string, fileName: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return '';
  const title = stripFileExtension(fileName);

  try {
    const parsed = JSON.parse(trimmed) as unknown;
    if (Array.isArray(parsed)) {
      const blocks = parsed.map((item, idx) => {
        if (typeof item === 'object' && item !== null) {
          return `## Record ${idx + 1}\n${JSON.stringify(item, null, 2)}`;
        }
        return `Record ${idx + 1}: ${String(item)}`;
      });
      return `# ${title}\n\n${blocks.join('\n\n')}`;
    }
    if (typeof parsed === 'object' && parsed !== null) {
      return `# ${title}\n\n${JSON.stringify(parsed, null, 2)}`;
    }
    return `# ${title}\n\n${String(parsed)}`;
  } catch {
    const lines = trimmed
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    const formatted: string[] = [`# ${title}`];
    lines.forEach((line, idx) => {
      try {
        const obj = JSON.parse(line) as unknown;
        formatted.push(`## Entry ${idx + 1}\n${JSON.stringify(obj, null, 2)}`);
      } catch {
        formatted.push(line);
      }
    });
    return formatted.join('\n\n');
  }
}

export function extractTextFromRtf(rtf: string): string {
  const withoutDestinations = rtf
    .replace(/\{\\\*[^{}]*\}/g, ' ')
    .replace(/\{\\(?:fonttbl|colortbl|stylesheet|info|pict|header|footer)[^{}]*\}/gi, ' ');

  const decodedHex = withoutDestinations.replace(/\\'([0-9a-f]{2})/gi, (_m, hex: string) =>
    String.fromCharCode(Number.parseInt(hex, 16))
  );

  return decodedHex
    .replace(/\\(?:par|line)\b\s?/gi, '\n')
    .replace(/\\tab\b\s?/gi, '\t')
    .replace(/\\[a-z]+-?\d*\s?/gi, '')
    .replace(/[{}]/g, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

async function inflateRawBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('This browser does not support native DOCX decompression (DecompressionStream).');
  }
  const stream = new DecompressionStream('deflate-raw');
  const writer = stream.writable.getWriter();
  const safeCopy = new Uint8Array(compressed.byteLength);
  safeCopy.set(compressed);
  await writer.write(safeCopy);
  await writer.close();
  const outBuf = await new Response(stream.readable).arrayBuffer();
  return new Uint8Array(outBuf);
}

async function extractZipEntryUtf8(buffer: ArrayBuffer, targetPath: string): Promise<string | null> {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);

  const minPos = Math.max(0, bytes.length - 65557);
  let eocdOffset = -1;
  for (let pos = bytes.length - 22; pos >= minPos; pos--) {
    if (view.getUint32(pos, true) === 0x06054b50) {
      eocdOffset = pos;
      break;
    }
  }
  if (eocdOffset < 0) return null;

  const cdEntries = view.getUint16(eocdOffset + 10, true);
  let cdOffset = view.getUint32(eocdOffset + 16, true);
  const decoder = new TextDecoder('utf-8');

  for (let i = 0; i < cdEntries; i++) {
    if (cdOffset + 46 > bytes.length || view.getUint32(cdOffset, true) !== 0x02014b50) {
      break;
    }
    const compressionMethod = view.getUint16(cdOffset + 10, true);
    const compressedSize = view.getUint32(cdOffset + 20, true);
    const fileNameLen = view.getUint16(cdOffset + 28, true);
    const extraLen = view.getUint16(cdOffset + 30, true);
    const commentLen = view.getUint16(cdOffset + 32, true);
    const localHeaderOffset = view.getUint32(cdOffset + 42, true);

    const entryName = decoder.decode(bytes.subarray(cdOffset + 46, cdOffset + 46 + fileNameLen));
    cdOffset += 46 + fileNameLen + extraLen + commentLen;

    if (entryName !== targetPath) continue;
    if (localHeaderOffset + 30 > bytes.length || view.getUint32(localHeaderOffset, true) !== 0x04034b50) {
      return null;
    }

    const localNameLen = view.getUint16(localHeaderOffset + 26, true);
    const localExtraLen = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + localNameLen + localExtraLen;
    const rawSlice = bytes.subarray(dataStart, dataStart + compressedSize);

    if (compressionMethod === 0) {
      return decoder.decode(rawSlice);
    }
    if (compressionMethod === 8) {
      const inflated = await inflateRawBytes(rawSlice);
      return decoder.decode(inflated);
    }
    throw new Error(`Unsupported DOCX compression method (${compressionMethod}).`);
  }

  return null;
}

export async function parseDocxBuffer(buffer: ArrayBuffer, fileName: string): Promise<ParseResult> {
  const xml = await extractZipEntryUtf8(buffer, 'word/document.xml');
  if (!xml) {
    throw new Error(
      `Could not extract text from "${fileName}". Ensure it is a valid .docx document (legacy binary .doc files should be saved as .docx or .pdf).`
    );
  }

  const paragraphs: string[] = [];
  const pRegex = /<w:p\b[^>]*>([\s\S]*?)<\/w:p>/g;
  let match: RegExpExecArray | null = pRegex.exec(xml);

  while (match !== null) {
    const inner = match[1];
    const headingMatch = /<w:pStyle\b[^>]*w:val="Heading(\d)"/i.exec(inner);
    const textTokens: string[] = [];
    const tokenRegex = /<w:t\b[^>]*>([\s\S]*?)<\/w:t>|<w:tab\s*\/>|<w:br\b[^>]*\/>/g;
    let tok: RegExpExecArray | null = tokenRegex.exec(inner);
    while (tok !== null) {
      if (typeof tok[1] === 'string') {
        textTokens.push(decodeXmlEntities(tok[1]));
      } else if (tok[0].startsWith('<w:tab')) {
        textTokens.push('\t');
      } else {
        textTokens.push('\n');
      }
      tok = tokenRegex.exec(inner);
    }

    const line = textTokens.join('').replace(/[ \t]+/g, ' ').trim();
    if (line) {
      if (headingMatch?.[1]) {
        const level = Math.min(4, Math.max(1, Number.parseInt(headingMatch[1], 10)));
        paragraphs.push(`${'#'.repeat(level)} ${line}`);
      } else {
        paragraphs.push(line);
      }
    }
    match = pRegex.exec(xml);
  }

  const fullText = paragraphs.join('\n\n').trim();
  if (!fullText) {
    throw new Error(`DOCX "${fileName}" contains no extractable text.`);
  }

  return parsePlainOrMarkdown(fullText, fileName, 'markdown');
}

export async function parseNonPdfBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  mimeType?: string
): Promise<ParseResult> {
  const bytes = new Uint8Array(buffer);
  const ext = getFileExtension(fileName);
  const sourceType = detectSourceType(fileName, mimeType);

  if (
    ext === 'docx' ||
    mimeType === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
  ) {
    return parseDocxBuffer(buffer, fileName);
  }

  if (UNSUPPORTED_BINARY_EXTENSIONS.has(ext) || looksLikeBinaryBuffer(bytes)) {
    throw new Error(
      `Unsupported binary file "${fileName}". Supported formats: ${SUPPORTED_FORMAT_SUMMARY}.`
    );
  }

  const decoded = new TextDecoder('utf-8').decode(buffer);
  let normalizedText = decoded;
  let effectiveSourceType: 'markdown' | 'text' = sourceType === 'markdown' ? 'markdown' : 'text';

  if (ext === 'html' || ext === 'htm' || mimeType === 'text/html') {
    normalizedText = extractTextFromHtml(decoded);
    effectiveSourceType = 'markdown';
  } else if (ext === 'csv' || mimeType === 'text/csv') {
    normalizedText = extractTextFromCsv(decoded, fileName, ',');
    effectiveSourceType = 'text';
  } else if (ext === 'tsv' || mimeType === 'text/tab-separated-values') {
    normalizedText = extractTextFromCsv(decoded, fileName, '\t');
    effectiveSourceType = 'text';
  } else if (ext === 'json' || ext === 'jsonl' || ext === 'ndjson' || mimeType === 'application/json') {
    normalizedText = extractTextFromJsonOrJsonl(decoded, fileName);
    effectiveSourceType = 'text';
  } else if (ext === 'rtf' || mimeType === 'application/rtf' || decoded.trimStart().startsWith('{\\rtf')) {
    normalizedText = extractTextFromRtf(decoded);
    effectiveSourceType = 'text';
  }

  return parsePlainOrMarkdown(normalizedText, fileName, effectiveSourceType);
}
