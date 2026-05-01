-- pgvector + 한국어 FTS 초기 스키마
-- docker compose up 시 자동 실행됨

CREATE EXTENSION IF NOT EXISTS vector;

-- 문서 청크 테이블
-- 프로덕션 PHP 시스템과 동일한 컬럼 구조로 비교 가능하게 설계
CREATE TABLE IF NOT EXISTS doc_chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT NOT NULL,           -- 원본 문서 식별자 (예: 'hr_policy_2024')
    chunk_idx    INT  NOT NULL,           -- 문서 내 청크 순서
    parent_id    TEXT,                    -- Parent-Child Chunking용 (Phase 2)
    title        TEXT,                    -- 문서 제목
    chunk_text   TEXT NOT NULL,           -- 청크 본문
    metadata     JSONB DEFAULT '{}'::jsonb,
    embedding    vector(1024),            -- bge-m3 임베딩 차원
    created_at   TIMESTAMPTZ DEFAULT NOW(),

    UNIQUE (doc_id, chunk_idx)
);

-- HNSW 인덱스 (cosine 거리)
-- 프로덕션 파라미터: m=16, ef_construction=64 (속도/정확도 균형)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON doc_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- doc_id 검색용 보조 인덱스
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON doc_chunks (doc_id);

-- 메타데이터 GIN 인덱스 (필터링용)
CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin ON doc_chunks USING gin (metadata);

-- 사용자 정의 통계 (디버깅용)
COMMENT ON TABLE doc_chunks IS '한국어 RAG 데모: 청크 + bge-m3 임베딩 + 메타데이터';
