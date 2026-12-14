import assert from 'node:assert/strict';
import test from 'node:test';
import type { Chunk, ParsedPage } from '../../domain/schemas';
import { computeSha256Hex } from '../ingestion/hash';
import { InvertedBm25Index, searchBm25 } from './bm25';
import { chunkFixedSize, chunkSemanticStructureAware, estimateTokenCount } from './chunkers';
import {
  ABSTENTION_MESSAGE,
  evaluateAbstention,
  extractCitedIndices,
  isAbstentionAnswer,
} from './grounding';
import {
  buildCitationPermutation,
  buildSubsetCitationMap,
  isIdentityPermutation,
  remapAndValidateSupersetAnswer,
  StreamingCitationRemapper,
} from './pipelineUtils';
import { fuseReciprocalRank } from './rrf';
import { CorpusSearchIndex } from './searchIndex';
import { LruCache, TopKMinHeap } from './structures';
import { ContiguousVectorMatrix, cosineSimilarity } from './vector';

test('SHA-256 content hash is deterministic and 64 hex characters', async () => {
  const hashA = await computeSha256Hex('Helios Raft consensus');
  const hashB = await computeSha256Hex('Helios Raft consensus');
  const hashC = await computeSha256Hex('Helios Raft consensus!');
  assert.equal(hashA.length, 64);
  assert.equal(hashA, hashB);
  assert.notEqual(hashA, hashC);
});

test('fixed-size chunker creates overlapping chunks and tracks boundaries', () => {
  const pages: ParsedPage[] = [
    {
      pageNumber: 1,
      headings: ['1. Storage Engine'],
      text: `# 1. Storage Engine\n\n${'Alpha beta gamma delta epsilon zeta eta theta. '.repeat(25)}`,
    },
  ];
  const chunks = chunkFixedSize(pages, {
    documentId: 'doc_1',
    strategy: 'fixed',
    chunkSize: 300,
    chunkOverlap: 60,
  });

  assert.ok(chunks.length >= 3, `Expected >= 3 chunks, got ${chunks.length}`);
  assert.equal(chunks[0].overlapEnd, 0);
  assert.ok(chunks[1].overlapEnd > 0, 'Second chunk should record positive overlapEnd');
  assert.equal(chunks[0].pageNumber, 1);
  assert.ok(chunks[0].tokenCount > 0);
});

test('semantic structure-aware chunker preserves section headings and splits on similarity drop', async () => {
  const pages: ParsedPage[] = [
    {
      pageNumber: 1,
      headings: ['1. Raft', '2. Security'],
      text: [
        '## 1. Raft',
        'Raft consensus uses 5 replicas across 3 availability zones with 250ms heartbeats.',
        'Leader election completes within 3.2 seconds at P99 with zero acknowledged data loss.',
        '## 2. Security',
        'All inter-node traffic is encrypted with mTLS 1.3 and SPIFFE X.509 certificates.',
      ].join('\n\n'),
    },
  ];

  // Orthogonal vectors for block 1 vs block 2 trigger similarity drop inside section 1
  const mockEmbed = async (texts: string[]): Promise<number[][]> =>
    texts.map((_, i) => (i % 2 === 0 ? [1, 0, 0] : [0, 1, 0]));

  const chunks = await chunkSemanticStructureAware(
    pages,
    {
      documentId: 'doc_sem',
      strategy: 'semantic',
      chunkSize: 600,
      chunkOverlap: 40,
      semanticDropThreshold: 0.7,
    },
    mockEmbed
  );

  assert.ok(chunks.length >= 2);
  const headers = chunks.map((c) => c.sectionHeader);
  assert.ok(headers.includes('1. Raft'));
  assert.ok(headers.includes('2. Security'));
});

test('BM25 lexical search ranks exact technical terms highest', () => {
  const matches = searchBm25(
    'SplitTrigger 640 MB range',
    [
      { id: 'c1', sectionHeader: 'Security', text: 'Mutual TLS 1.3 rotates certificates every 12 hours.' },
      { id: 'c2', sectionHeader: 'Sharding', text: 'When a range exceeds 640 MB, the leaseholder proposes an atomic SplitTrigger command.' },
      { id: 'c3', sectionHeader: 'WAL', text: 'Write-Ahead Log segments are 64 MB files.' },
    ],
    3
  );

  assert.equal(matches[0]?.id, 'c2');
  assert.ok(matches[0].score > (matches[1]?.score ?? 0));
});

test('Reciprocal Rank Fusion (k=60) fuses dense and sparse rankings accurately', () => {
  const chunks: Chunk[] = [
    {
      id: 'c_dense_only',
      documentId: 'd1',
      chunkIndex: 0,
      pageNumber: 1,
      sectionHeader: 'Intro',
      content: 'General architecture overview without keywords.',
      tokenCount: estimateTokenCount('General architecture overview without keywords.'),
      charStart: 0,
      charEnd: 46,
      overlapStart: 0,
      overlapEnd: 0,
      strategy: 'semantic',
      embedding: [0.99, 0.05, 0],
      createdAt: '2026-01-01T00:00:00Z',
    },
    {
      id: 'c_both',
      documentId: 'd1',
      chunkIndex: 1,
      pageNumber: 2,
      sectionHeader: 'WAL',
      content: 'Write-Ahead Log uses CRC32C checksums and 64 MB files with group commit.',
      tokenCount: 15,
      charStart: 0,
      charEnd: 72,
      overlapStart: 0,
      overlapEnd: 0,
      strategy: 'semantic',
      embedding: [0.95, 0.1, 0],
      createdAt: '2026-01-01T00:00:00Z',
    },
    {
      id: 'c_unrelated',
      documentId: 'd1',
      chunkIndex: 2,
      pageNumber: 3,
      sectionHeader: 'Misc',
      content: 'Completely unrelated paragraph about gardening.',
      tokenCount: 6,
      charStart: 0,
      charEnd: 47,
      overlapStart: 0,
      overlapEnd: 0,
      strategy: 'semantic',
      embedding: [0, 0, 1],
      createdAt: '2026-01-01T00:00:00Z',
    },
  ];

  const fused = fuseReciprocalRank({
    query: 'CRC32C Write-Ahead Log 64 MB',
    queryEmbedding: [1, 0, 0],
    chunks,
    documentTitles: new Map([['d1', 'Helios Spec']]),
    mode: 'hybrid',
    topK: 3,
    rrfK: 60,
  });

  // c_both is dense rank #2 (1/62) + sparse rank #1 (1/61) = 0.03252 > c_dense_only (1/61 = 0.01639)
  assert.equal(fused[0].chunkId, 'c_both');
  assert.equal(fused[0].citationIndex, 1);
  assert.ok((fused[0].rrfScore ?? 0) > (fused[1].rrfScore ?? 0));
  assert.ok(cosineSimilarity([1, 0], [1, 0]) > 0.999);
});

test('deterministic abstention guard and inline citation extractor behave predictably', () => {
  const lowConfidence = evaluateAbstention(
    [
      {
        chunkId: 'c1',
        documentId: 'd1',
        documentTitle: 'Doc',
        chunkIndex: 0,
        citationIndex: 1,
        pageNumber: 1,
        sectionHeader: 'Intro',
        content: 'Text',
        tokenCount: 1,
        cosineScore: 0.31,
        bm25Score: null,
        rrfScore: 0.016,
        rerankScore: 0.28,
        rerankRationale: 'Irrelevant',
        denseRank: 1,
        sparseRank: null,
        effectiveScore: 0.28,
      },
    ],
    0.45
  );

  assert.equal(lowConfidence.shouldAbstain, true);
  assert.ok(lowConfidence.reason?.includes('0.45'));
  assert.equal(isAbstentionAnswer(ABSTENTION_MESSAGE), true);

  const citations = extractCitedIndices(
    'Helios uses 5 replicas [1] and rotates mTLS certs every 12h [3][1], ignoring invalid [99].',
    4
  );
  assert.deepEqual(citations, [1, 3]);
});

test('TopKMinHeap maintains exact O(K) capacity and descending order', () => {
  const heap = new TopKMinHeap<{ id: string; score: number }>(3, (x) => x.score);
  const values = [0.2, 0.91, 0.44, 0.99, 0.15, 0.77, 0.88, 0.01];
  values.forEach((score, i) => heap.push({ id: `v${i}`, score }));

  assert.equal(heap.size, 3);
  const top = heap.toSortedDescending();
  assert.deepEqual(
    top.map((t) => t.score),
    [0.99, 0.91, 0.88]
  );
});

test('LruCache enforces bounded O(1) eviction and recency promotion', () => {
  const cache = new LruCache<string, number>(2, 60_000);
  cache.set('a', 1);
  cache.set('b', 2);
  // Access 'a' so 'b' becomes LRU
  assert.equal(cache.get('a'), 1);
  cache.set('c', 3);

  assert.equal(cache.size, 2);
  assert.equal(cache.get('b'), undefined);
  assert.equal(cache.get('a'), 1);
  assert.equal(cache.get('c'), 3);
});

test('ContiguousVectorMatrix matches cosineSimilarity and halves vector memory footprint', () => {
  const entries = [
    { id: 'c1', documentId: 'd1', embedding: [3, 4, 0, 0] },
    { id: 'c2', documentId: 'd1', embedding: [0, 5, 12, 0] },
    { id: 'c3', documentId: 'd2', embedding: [1, 1, 1, 1] },
  ];
  const matrix = new ContiguousVectorMatrix(entries);

  // 3 vectors x 4 dims x 4 bytes (Float32) + 3 valid flags = 51 bytes (vs 96+ bytes for 64-bit floats)
  assert.equal(matrix.byteLength, 3 * 4 * 4 + 3);

  const query = [0.6, 0.8, 0, 0];
  const allMatches = matrix.searchTopK(query, 3);
  assert.equal(allMatches[0].id, 'c1');
  assert.ok(Math.abs(allMatches[0].score - cosineSimilarity(query, entries[0].embedding)) < 1e-5);

  const d2Only = matrix.searchTopK(query, 3, new Set(['d2']));
  assert.equal(d2Only.length, 1);
  assert.equal(d2Only[0].id, 'c3');
});

test('InvertedBm25Index reuses scratch buffers across queries and supports doc filtering', () => {
  const index = new InvertedBm25Index([
    { id: 'c1', documentId: 'd1', sectionHeader: 'Consensus', text: 'Raft uses 5 replicas and 250ms heartbeats.' },
    { id: 'c2', documentId: 'd2', sectionHeader: 'Security', text: 'mTLS 1.3 rotates X.509 certificates every 12 hours.' },
    { id: 'c3', documentId: 'd1', sectionHeader: 'WAL', text: 'Group commit flushes 64 MB WAL segments with CRC32C.' },
  ]);

  const first = index.search('CRC32C WAL segments', 2);
  assert.equal(first[0]?.id, 'c3');

  const second = index.search('mTLS certificates', 2);
  assert.equal(second[0]?.id, 'c2');

  const filtered = index.search('mTLS certificates', 2, { allowedDocIds: new Set(['d1']) });
  assert.equal(filtered.length, 0);
});

test('CorpusSearchIndex outperforms naive scan on 2,000 x 768d corpus with identical top ranking', () => {
  const N = 2000;
  const D = 768;
  const chunks: Chunk[] = new Array(N);
  const queryEmbedding = new Array<number>(D).fill(0);
  queryEmbedding[0] = 1;
  queryEmbedding[7] = 0.5;

  for (let i = 0; i < N; i++) {
    const emb = new Array<number>(D).fill(0);
    emb[i % D] = 1;
    if (i === 1337) {
      emb[0] = 0.98;
      emb[7] = 0.49;
    }
    chunks[i] = {
      id: `chk_${i}`,
      documentId: i % 2 === 0 ? 'doc_a' : 'doc_b',
      chunkIndex: i,
      pageNumber: (i % 20) + 1,
      sectionHeader: i === 1337 ? 'Raft Leaseholder SplitTrigger' : `Section ${i % 40}`,
      content:
        i === 1337
          ? 'Helios Raft leaseholder triggers SplitTrigger at 640 MB with CRC32C WAL verification.'
          : `Background storage telemetry paragraph number ${i} describing compaction and range balancing.`,
      tokenCount: 16,
      charStart: 0,
      charEnd: 90,
      overlapStart: 0,
      overlapEnd: 0,
      strategy: 'semantic',
      embedding: emb,
      createdAt: '2026-01-01T00:00:00Z',
    };
  }

  const titles = new Map([
    ['doc_a', 'Spec A'],
    ['doc_b', 'Spec B'],
  ]);
  const index = new CorpusSearchIndex(chunks, titles);

  const naiveStart = performance.now();
  const naiveRes = fuseReciprocalRank({
    query: 'SplitTrigger 640 MB CRC32C Raft leaseholder',
    queryEmbedding,
    chunks,
    documentTitles: titles,
    mode: 'hybrid',
    topK: 5,
    rrfK: 60,
  });
  const naiveMs = performance.now() - naiveStart;

  const indexedStart = performance.now();
  const indexedRes = index.search({
    query: 'SplitTrigger 640 MB CRC32C Raft leaseholder',
    queryEmbedding,
    documentIds: ['doc_a', 'doc_b'],
    mode: 'hybrid',
    topK: 5,
    rrfK: 60,
  });
  const indexedMs = performance.now() - indexedStart;

  assert.equal(indexedRes[0]?.chunkId, 'chk_1337');
  assert.equal(indexedRes[0]?.chunkId, naiveRes[0]?.chunkId);
  assert.ok(
    indexedMs < naiveMs / 2,
    `Expected CorpusSearchIndex (${indexedMs.toFixed(2)}ms) to be >2x faster than naive scan (${naiveMs.toFixed(2)}ms)`
  );
});

test('speculative citation permutation detects hits, misses, and remaps split SSE tokens safely', () => {
  const identity = buildCitationPermutation(['c1', 'c2', 'c3'], ['c1', 'c2', 'c3']);
  assert.ok(identity !== null);
  assert.equal(isIdentityPermutation(identity), true);

  const miss = buildCitationPermutation(['c1', 'c2', 'c3'], ['c1', 'c2', 'c99']);
  assert.equal(miss, null);

  // Reranker swapped c1 <-> c2 and kept c3
  const swapped = buildCitationPermutation(['c1', 'c2', 'c3'], ['c2', 'c1', 'c3']);
  assert.ok(swapped !== null);
  assert.equal(isIdentityPermutation(swapped), false);

  const remapper = new StreamingCitationRemapper(swapped);
  // Deliberately split "[1]" and "[2]" right across chunk boundaries
  const deltas = ['Raft uses 5 replicas [', '1', '] and 250ms heartbeats [2][', '3].'];
  let output = '';
  for (const d of deltas) {
    output += remapper.push(d);
  }
  output += remapper.flush();

  assert.equal(output, 'Raft uses 5 replicas [2] and 250ms heartbeats [1][3].');

  // Superset speculation: fetchK=5 -> rerankedTopK=3 (c5 jumped to #1, c1 to #2, c2 to #3; c3 & c4 dropped)
  const subsetMap = buildSubsetCitationMap(['c1', 'c2', 'c3', 'c4', 'c5'], ['c5', 'c1', 'c2']);
  assert.equal(
    remapAndValidateSupersetAnswer('Heartbeat is 250ms [5] and factor is 5 [1][2].', subsetMap),
    'Heartbeat is 250ms [1] and factor is 5 [2][3].'
  );
  // Citing dropped chunk [4] must be rejected so caller cleanly falls back
  assert.equal(
    remapAndValidateSupersetAnswer('Unsupported detail [4] and [1].', subsetMap),
    null
  );
});
