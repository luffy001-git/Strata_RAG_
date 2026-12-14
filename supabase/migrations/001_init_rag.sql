-- Strata RAG Workbench — Production PostgreSQL + pgvector + tsvector Schema
-- Migration: 001_init_rag.sql
-- Compatible with Supabase PostgreSQL 15+ and pgvector >= 0.7.0

-- 1. Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 2. Documents table (with SHA-256 content hash for idempotent deduplication)
CREATE TABLE IF NOT EXISTS public.documents (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  file_name TEXT NOT NULL,
  source_type TEXT NOT NULL CHECK (source_type IN ('pdf', 'markdown', 'text')),
  content_hash TEXT NOT NULL UNIQUE,
  byte_size INTEGER NOT NULL DEFAULT 0,
  page_count INTEGER NOT NULL DEFAULT 1,
  chunk_count INTEGER NOT NULL DEFAULT 0,
  total_tokens INTEGER NOT NULL DEFAULT 0,
  chunking_strategy TEXT NOT NULL CHECK (chunking_strategy IN ('fixed', 'semantic')),
  chunk_size INTEGER NOT NULL DEFAULT 600,
  chunk_overlap INTEGER NOT NULL DEFAULT 100,
  raw_pages JSONB NOT NULL DEFAULT '[]'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON public.documents (content_hash);
CREATE INDEX IF NOT EXISTS idx_documents_updated_at ON public.documents (updated_at DESC);

-- 3. Chunks table (768-dim Gemini embeddings + generated English tsvector for BM25/FTS)
CREATE TABLE IF NOT EXISTS public.chunks (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
  chunk_index INTEGER NOT NULL,
  page_number INTEGER NOT NULL DEFAULT 1,
  section_header TEXT NOT NULL DEFAULT '',
  content TEXT NOT NULL,
  token_count INTEGER NOT NULL DEFAULT 0,
  char_start INTEGER NOT NULL DEFAULT 0,
  char_end INTEGER NOT NULL DEFAULT 0,
  overlap_start INTEGER NOT NULL DEFAULT 0,
  overlap_end INTEGER NOT NULL DEFAULT 0,
  strategy TEXT NOT NULL CHECK (strategy IN ('fixed', 'semantic')),
  embedding VECTOR(768) NOT NULL,
  content_tsv TSVECTOR GENERATED ALWAYS AS (
    setweight(to_tsvector('english', COALESCE(section_header, '')), 'A') ||
    setweight(to_tsvector('english', COALESCE(content, '')), 'B')
  ) STORED,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON public.chunks (document_id, chunk_index);

-- HNSW approximate nearest neighbor index for cosine similarity search
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
  ON public.chunks
  USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);

-- GIN full-text search index for lexical sparse retrieval
CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv_gin
  ON public.chunks
  USING gin (content_tsv);

-- 4. Query observability traces
CREATE TABLE IF NOT EXISTS public.query_traces (
  id TEXT PRIMARY KEY,
  query TEXT NOT NULL,
  document_ids TEXT[] NOT NULL DEFAULT '{}',
  strategy JSONB NOT NULL,
  answer TEXT NOT NULL,
  abstained BOOLEAN NOT NULL DEFAULT FALSE,
  abstention_reason TEXT,
  top_confidence_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  cited_chunk_indices INTEGER[] NOT NULL DEFAULT '{}',
  retrieved_chunks JSONB NOT NULL DEFAULT '[]'::jsonb,
  latencies JSONB NOT NULL,
  usage JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_traces_created_at ON public.query_traces (created_at DESC);

-- 5. Evaluation datasets
CREATE TABLE IF NOT EXISTS public.eval_datasets (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  document_id TEXT REFERENCES public.documents(id) ON DELETE SET NULL,
  cases JSONB NOT NULL DEFAULT '[]'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 6. Evaluation runs
CREATE TABLE IF NOT EXISTS public.eval_runs (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  dataset_id TEXT NOT NULL,
  dataset_name TEXT NOT NULL,
  document_ids TEXT[] NOT NULL DEFAULT '{}',
  strategy JSONB NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'stopped', 'failed')),
  summary JSONB NOT NULL,
  started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  completed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_started_at ON public.eval_runs (started_at DESC);

-- 7. Per-case evaluation results
CREATE TABLE IF NOT EXISTS public.eval_results (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES public.eval_runs(id) ON DELETE CASCADE,
  case_id TEXT NOT NULL,
  question TEXT NOT NULL,
  expected_answer TEXT NOT NULL,
  ground_truth_snippet TEXT NOT NULL,
  expected_page INTEGER,
  is_unanswerable BOOLEAN NOT NULL DEFAULT FALSE,
  actual_answer TEXT NOT NULL,
  abstained BOOLEAN NOT NULL DEFAULT FALSE,
  hit_at_k BOOLEAN NOT NULL DEFAULT FALSE,
  reciprocal_rank DOUBLE PRECISION NOT NULL DEFAULT 0,
  groundedness_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  citation_accuracy_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  has_hallucinated_citation BOOLEAN NOT NULL DEFAULT FALSE,
  abstention_correct BOOLEAN NOT NULL DEFAULT FALSE,
  judge_rationale TEXT NOT NULL DEFAULT '',
  top_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
  total_tokens INTEGER NOT NULL DEFAULT 0,
  estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
  retrieved_chunk_ids TEXT[] NOT NULL DEFAULT '{}',
  retrieved_pages INTEGER[] NOT NULL DEFAULT '{}',
  error TEXT
);

CREATE INDEX IF NOT EXISTS idx_eval_results_run_id ON public.eval_results (run_id);

-- 8. Hybrid Search RPC combining Dense pgvector Cosine + Sparse PostgreSQL FTS via RRF (k = 60)
CREATE OR REPLACE FUNCTION public.match_chunks_hybrid(
  query_text TEXT,
  query_embedding VECTOR(768),
  filter_document_ids TEXT[] DEFAULT NULL,
  match_count INTEGER DEFAULT 10,
  rrf_k INTEGER DEFAULT 60,
  retrieval_mode TEXT DEFAULT 'hybrid'
)
RETURNS TABLE (
  chunk_id TEXT,
  document_id TEXT,
  document_title TEXT,
  chunk_index INTEGER,
  page_number INTEGER,
  section_header TEXT,
  content TEXT,
  token_count INTEGER,
  cosine_score DOUBLE PRECISION,
  bm25_score DOUBLE PRECISION,
  rrf_score DOUBLE PRECISION,
  dense_rank INTEGER,
  sparse_rank INTEGER
)
LANGUAGE SQL
STABLE
AS $$
WITH scoped_chunks AS (
  SELECT
    c.id,
    c.document_id,
    d.title AS document_title,
    c.chunk_index,
    c.page_number,
    c.section_header,
    c.content,
    c.token_count,
    c.embedding,
    c.content_tsv
  FROM public.chunks c
  JOIN public.documents d ON d.id = c.document_id
  WHERE filter_document_ids IS NULL
     OR array_length(filter_document_ids, 1) IS NULL
     OR c.document_id = ANY(filter_document_ids)
),
dense AS (
  SELECT
    sc.id,
    (1.0 - (sc.embedding <=> query_embedding))::DOUBLE PRECISION AS cosine_score,
    ROW_NUMBER() OVER (ORDER BY sc.embedding <=> query_embedding ASC)::INTEGER AS dense_rank
  FROM scoped_chunks sc
  WHERE retrieval_mode IN ('dense', 'hybrid')
  ORDER BY sc.embedding <=> query_embedding ASC
  LIMIT GREATEST(match_count * 4, 40)
),
sparse AS (
  SELECT
    sc.id,
    ts_rank_cd(sc.content_tsv, websearch_to_tsquery('english', query_text))::DOUBLE PRECISION AS bm25_score,
    ROW_NUMBER() OVER (
      ORDER BY ts_rank_cd(sc.content_tsv, websearch_to_tsquery('english', query_text)) DESC
    )::INTEGER AS sparse_rank
  FROM scoped_chunks sc
  WHERE retrieval_mode IN ('bm25', 'hybrid')
    AND sc.content_tsv @@ websearch_to_tsquery('english', query_text)
  ORDER BY bm25_score DESC
  LIMIT GREATEST(match_count * 4, 40)
),
fused AS (
  SELECT
    COALESCE(d.id, s.id) AS id,
    d.cosine_score,
    s.bm25_score,
    d.dense_rank,
    s.sparse_rank,
    (
      CASE WHEN d.dense_rank IS NOT NULL THEN 1.0 / (rrf_k + d.dense_rank) ELSE 0.0 END +
      CASE WHEN s.sparse_rank IS NOT NULL THEN 1.0 / (rrf_k + s.sparse_rank) ELSE 0.0 END
    )::DOUBLE PRECISION AS rrf_score
  FROM dense d
  FULL OUTER JOIN sparse s ON d.id = s.id
)
SELECT
  sc.id AS chunk_id,
  sc.document_id,
  sc.document_title,
  sc.chunk_index,
  sc.page_number,
  sc.section_header,
  sc.content,
  sc.token_count,
  f.cosine_score,
  f.bm25_score,
  f.rrf_score,
  f.dense_rank,
  f.sparse_rank
FROM fused f
JOIN scoped_chunks sc ON sc.id = f.id
ORDER BY
  CASE
    WHEN retrieval_mode = 'dense' THEN COALESCE(f.cosine_score, -1.0)
    WHEN retrieval_mode = 'bm25' THEN COALESCE(f.bm25_score, 0.0)
    ELSE f.rrf_score
  END DESC
LIMIT match_count;
$$;
