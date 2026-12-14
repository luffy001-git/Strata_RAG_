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

export const SAMPLE_TECHNICAL_SPEC = {
  fileName: 'helios-distributed-kv-architecture.md',
  mimeType: 'text/markdown',
  content: `# Helios Distributed Key-Value Store: Production Architecture Specification

## 1. Executive Summary & Consistency Guarantees
Helios is a strongly consistent, multi-region distributed key-value storage engine designed for low-latency financial ledgers and metadata planes. Every write operation is replicated across a Raft consensus group of 5 replicas spanning 3 availability zones before client acknowledgment.

By default, Helios provides linearizable reads via ReadIndex leases lasting 2,500 milliseconds. Stale follower reads are explicitly opt-in via the \`ReadConsistency.BOUNDED_STALE\` flag, which bounds maximum staleness to 5,000 milliseconds using closed-timestamp propagation.

<!-- pagebreak -->

## 2. Storage Engine & Write-Ahead Log (WAL)
Each storage node persists state using an LSM-tree backed by NVMe SSDs with direct I/O enabled. Incoming mutations are first appended to a CRC32C-checksummed Write-Ahead Log (WAL) segmented into 64 MB files. Group commit batches fsync calls every 2 milliseconds or once 512 KB of buffered entries accumulate, whichever occurs first.

Compaction utilizes a leveled strategy (L0 through L6) with a level-size multiplier of 10x. When L0 accumulates more than 12 SSTables, write throttling engages at 40 MB/s; at 20 L0 tables, foreground writes stall until background compaction drains below 8 tables.

## 3. Sharding, Partitioning & Range Splits
Keyspace partitioning uses dynamic range splitting rather than consistent hashing, enabling efficient lexicographical range scans. Each range (shard) targets a nominal size of 512 MB. When a range exceeds 640 MB, the leaseholder proposes an atomic SplitTrigger command through Raft, dividing the range at the empirical median key.

Empty or cold ranges smaller than 64 MB are merged automatically with adjacent shards during the nightly maintenance window (02:00–04:00 UTC) provided their combined QPS stays below 1,500 requests per second.

<!-- pagebreak -->

## 4. Failure Detection, Failover & Disaster Recovery
Leader liveness is monitored via heartbeat intervals of 250 milliseconds with a randomized election timeout between 1,000 and 2,000 milliseconds. If a primary availability zone experiences a complete power outage, automatic Raft leader re-election completes within a P99 target of 3.2 seconds with zero acknowledged data loss (RPO = 0).

Point-in-time recovery (PITR) is supported up to 35 days via continuous incremental snapshots streamed to immutable object storage every 15 minutes. Full cluster restoration of a 4 TB dataset achieves an RTO of 22 minutes when hydrating across 16 parallel restore workers.

## 5. Observability, Rate Limiting & Security Controls
All inter-node RPC traffic uses mutual TLS (mTLS 1.3) with short-lived SPIFFE X.509 certificates rotated automatically every 12 hours. Encryption at rest employs AES-256-GCM with per-SSTable data encryption keys wrapped by an external KMS.

Per-tenant token-bucket rate limiters enforce burst capacity up to 2x provisioned IOPS for 10 seconds before returning HTTP 429 / gRPC \`RESOURCE_EXHAUSTED\` with an exponential retry-after hint. Telemetry exports OpenTelemetry traces at a 1% head-sampling rate for nominal requests and 100% tail-sampling for any RPC exceeding 150 milliseconds.
`,
};
