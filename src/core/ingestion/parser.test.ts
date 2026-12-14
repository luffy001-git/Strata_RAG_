import assert from 'node:assert/strict';
import test from 'node:test';
import {
  extractTextFromCsv,
  extractTextFromHtml,
  extractTextFromJsonOrJsonl,
  extractTextFromRtf,
  parseDocxBuffer,
  parseNonPdfBuffer,
} from './textExtractors';

function buildStoredZipBuffer(entries: Array<{ name: string; content: string }>): ArrayBuffer {
  const encoder = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const dataBytes = encoder.encode(entry.content);

    const local = new Uint8Array(30 + nameBytes.length + dataBytes.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(8, 0, true); // stored (uncompressed)
    lv.setUint32(18, dataBytes.length, true);
    lv.setUint32(22, dataBytes.length, true);
    lv.setUint16(26, nameBytes.length, true);
    local.set(nameBytes, 30);
    local.set(dataBytes, 30 + nameBytes.length);
    localParts.push(local);

    const central = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(10, 0, true);
    cv.setUint32(20, dataBytes.length, true);
    cv.setUint32(24, dataBytes.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint32(42, offset, true);
    central.set(nameBytes, 46);
    centralParts.push(central);

    offset += local.length;
  }

  const centralSize = centralParts.reduce((s, p) => s + p.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);

  const totalLen = offset + centralSize + eocd.length;
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const part of [...localParts, ...centralParts, eocd]) {
    out.set(part, pos);
    pos += part.length;
  }
  return out.buffer;
}

test('extractTextFromHtml strips scripts/styles and preserves headings cleanly', () => {
  const html = `<!doctype html><html><head><style>body{color:red}</style></head>
    <body><h1>Architecture Overview</h1><p>Quorum replication &amp; WAL durability.</p>
    <script>alert(1)</script><h2>Latency SLA</h2><p>P99 under 5ms.</p></body></html>`;
  const text = extractTextFromHtml(html);
  assert.ok(text.includes('# Architecture Overview'));
  assert.ok(text.includes('Quorum replication & WAL durability.'));
  assert.ok(text.includes('## Latency SLA'));
  assert.ok(!text.includes('alert(1)'));
  assert.ok(!text.includes('color:red'));
});

test('extractTextFromCsv and extractTextFromJsonOrJsonl format structured files for RAG', () => {
  const csv = 'Service,Port,Protocol\nGateway,3001,"HTTP/1.1, SSE"\nStorage,5432,PostgreSQL';
  const csvOut = extractTextFromCsv(csv, 'services.csv');
  assert.ok(csvOut.includes('# services'));
  assert.ok(csvOut.includes('Service: Gateway | Port: 3001 | Protocol: HTTP/1.1, SSE'));

  const jsonOut = extractTextFromJsonOrJsonl('[{"service":"helios","rpo":0}]', 'config.json');
  assert.ok(jsonOut.includes('## Record 1'));
  assert.ok(jsonOut.includes('"helios"'));
});

test('extractTextFromRtf strips control codes and keeps readable paragraphs', () => {
  const rtf = '{\\rtf1\\ansi{\\fonttbl\\f0 Helvetica;}Quarterly Report\\par Revenue rose 24%.}';
  const text = extractTextFromRtf(rtf);
  assert.ok(text.includes('Quarterly Report'));
  assert.ok(text.includes('Revenue rose 24%.'));
  assert.ok(!text.includes('Helvetica'));
});

test('parseDocxBuffer extracts headings and paragraphs from a valid Office Open XML archive', async () => {
  const docXml = `<?xml version="1.0" encoding="UTF-8"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Helios Runbook</w:t></w:r></w:p>
        <w:p><w:r><w:t>Failover completes within 3.2 seconds with zero data loss.</w:t></w:r></w:p>
      </w:body>
    </w:document>`;
  const zipBuf = buildStoredZipBuffer([{ name: 'word/document.xml', content: docXml }]);
  const parsed = await parseDocxBuffer(zipBuf, 'helios-runbook.docx');
  assert.equal(parsed.title, 'Helios Runbook');
  assert.equal(parsed.sourceType, 'markdown');
  assert.ok(parsed.pages[0].text.includes('Failover completes within 3.2 seconds'));
});

test('parseNonPdfBuffer parses TXT/MD/CSV/HTML/DOCX and rejects raw binary PNG cleanly', async () => {
  const txtBytes = new TextEncoder().encode('# Notes\nHybrid retrieval fuses BM25 and dense vectors.');
  const txtRes = await parseNonPdfBuffer(txtBytes.buffer, 'notes.txt', 'text/plain');
  assert.equal(txtRes.title, 'Notes');
  assert.equal(txtRes.sourceType, 'text');

  const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]);
  await assert.rejects(
    () => parseNonPdfBuffer(pngBytes.buffer, 'diagram.png', 'image/png'),
    /Unsupported binary file/
  );
});
