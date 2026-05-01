"""한국어 그룹웨어 코퍼스를 청킹 + 임베딩 + pgvector에 적재.

사용법:
    uv run python -m src.ingest                # 전체 재적재
    uv run python -m src.ingest --truncate     # 기존 데이터 삭제 후 적재
    uv run python -m src.ingest --doc hr_annual_leave   # 특정 문서만

설계 결정:
- 임베딩은 Ollama HTTP를 직접 호출 (langchain-ollama도 가능하나, 배치 제어를 위해 직접)
- INSERT는 psycopg copy 대신 executemany. 90개 청크 규모에선 차이 무시 가능
- 임베딩 실패 시 tenacity로 5회 재시도 (Ollama가 가끔 timeout)

PHP 프로덕션과의 차이 (README 비교 표에 반영):
- PHP: PDO + prepared statement, 동기 직렬 처리
- Python: psycopg + 동일 동기 처리. 비동기 처리는 ROI 적어서 일부러 안 함.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from tenacity import retry, stop_after_attempt, wait_exponential

from src.chunking import Chunk, chunk_markdown
from src.config import (
    CORPUS_DIR,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    MANIFEST_PATH,
    OLLAMA_BASE_URL,
    PG_DSN,
)


# ============================================================
# 임베딩 (Ollama HTTP)
# ============================================================


@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=1, max=10))
def embed_one(text: str) -> list[float]:
    """단일 텍스트 임베딩. Ollama가 일시적으로 죽으면 재시도."""
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
        )
        resp.raise_for_status()
        embedding = resp.json()["embedding"]

    if len(embedding) != EMBEDDING_DIM:
        raise ValueError(
            f"임베딩 차원 불일치: 기대 {EMBEDDING_DIM}, 받음 {len(embedding)}. "
            f".env의 EMBEDDING_MODEL={EMBEDDING_MODEL}이 bge-m3인지 확인하세요."
        )
    return embedding


def embed_batch(texts: list[str], *, verbose: bool = True) -> list[list[float]]:
    """배치 임베딩. Ollama는 단일 prompt만 받으므로 순차 처리.

    실제 가속이 필요하면 멀티 인스턴스 Ollama + asyncio 권장하지만
    데모 규모(90개)에선 의미 없음.
    """
    embeddings: list[list[float]] = []
    for i, text in enumerate(texts):
        embeddings.append(embed_one(text))
        if verbose and (i + 1) % 10 == 0:
            print(f"  ... 임베딩 진행 {i + 1}/{len(texts)}")
    return embeddings


# ============================================================
# pgvector 적재
# ============================================================


def load_manifest() -> dict[str, dict[str, Any]]:
    """corpus_manifest.json 로드. doc_id를 키로 하는 딕셔너리 반환."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)
    return {doc["doc_id"]: doc for doc in manifest["documents"]}


def chunk_document(doc_meta: dict[str, Any]) -> list[Chunk]:
    """문서 1개를 읽어 청크 리스트로 변환."""
    md_path: Path = CORPUS_DIR / doc_meta["filename"]
    with open(md_path, encoding="utf-8") as f:
        markdown = f.read()
    return chunk_markdown(markdown, doc_title=doc_meta["title"])


def insert_chunks(
    conn: psycopg.Connection,
    doc_id: str,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    doc_meta: dict[str, Any],
) -> int:
    """doc_chunks 테이블에 INSERT. UPSERT(ON CONFLICT)로 재실행 안전."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"청크 수({len(chunks)})와 임베딩 수({len(embeddings)})가 다릅니다."
        )

    # 메타데이터 구성: 문서 레벨 메타 + 청크 레벨 메타 병합
    sql = """
        INSERT INTO doc_chunks
            (doc_id, chunk_idx, title, chunk_text, metadata, embedding)
        VALUES
            (%s, %s, %s, %s, %s::jsonb, %s)
        ON CONFLICT (doc_id, chunk_idx) DO UPDATE SET
            title       = EXCLUDED.title,
            chunk_text  = EXCLUDED.chunk_text,
            metadata    = EXCLUDED.metadata,
            embedding   = EXCLUDED.embedding,
            created_at  = NOW();
    """

    inserted = 0
    with conn.cursor() as cur:
        for chunk, emb in zip(chunks, embeddings, strict=True):
            metadata = {
                **chunk.metadata,
                "doc_number": doc_meta.get("doc_number"),
                "category": doc_meta.get("category"),
                "subcategory": doc_meta.get("subcategory"),
                "department": doc_meta.get("department"),
                "effective_date": doc_meta.get("effective_date"),
                "topics": doc_meta.get("topics", []),
            }
            cur.execute(
                sql,
                (
                    doc_id,
                    chunk.chunk_idx,
                    doc_meta["title"],
                    chunk.text,
                    json.dumps(metadata, ensure_ascii=False),
                    emb,
                ),
            )
            inserted += 1
    conn.commit()
    return inserted


def truncate_chunks(conn: psycopg.Connection) -> None:
    """기존 청크 전체 삭제."""
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE doc_chunks RESTART IDENTITY")
    conn.commit()
    print("✓ doc_chunks 테이블 비움")


# ============================================================
# 메인
# ============================================================


def run(target_doc_id: str | None = None, *, truncate: bool = False) -> None:
    """전체 적재 파이프라인 실행."""
    manifest = load_manifest()

    if target_doc_id:
        if target_doc_id not in manifest:
            print(f"✗ doc_id '{target_doc_id}'가 매니페스트에 없습니다.", file=sys.stderr)
            print(f"  사용 가능: {', '.join(manifest.keys())}", file=sys.stderr)
            sys.exit(1)
        target_docs = {target_doc_id: manifest[target_doc_id]}
    else:
        target_docs = manifest

    # 1. Ollama 헬스 체크
    print(f"▶ Ollama 헬스 체크: {OLLAMA_BASE_URL}")
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{OLLAMA_BASE_URL}/api/tags")
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            if not any(EMBEDDING_MODEL in m for m in models):
                print(
                    f"  ⚠ 모델 {EMBEDDING_MODEL}이(가) 없는 것 같습니다. "
                    f"`ollama pull {EMBEDDING_MODEL}` 먼저 실행하세요."
                )
            else:
                print(f"  ✓ 사용 가능 모델 확인: {EMBEDDING_MODEL}")
    except Exception as e:
        print(f"✗ Ollama 접속 실패: {e}", file=sys.stderr)
        print("  `ollama serve`가 실행 중인지 확인하세요.", file=sys.stderr)
        sys.exit(1)

    # 2. PostgreSQL 접속
    print(f"▶ PostgreSQL 접속: {PG_DSN.split('@')[-1]}")
    with psycopg.connect(PG_DSN, row_factory=dict_row) as conn:
        register_vector(conn)
        print("  ✓ pgvector 등록 완료")

        if truncate:
            truncate_chunks(conn)

        # 3. 문서별 청킹 → 임베딩 → INSERT
        total_chunks = 0
        for doc_id, doc_meta in target_docs.items():
            print(f"\n▶ {doc_id} ({doc_meta['title']})")
            chunks = chunk_document(doc_meta)
            print(f"  ✓ 청킹 완료: {len(chunks)}개")

            texts = [c.text for c in chunks]
            embeddings = embed_batch(texts)
            print(f"  ✓ 임베딩 완료: {len(embeddings)}개")

            count = insert_chunks(conn, doc_id, chunks, embeddings, doc_meta)
            print(f"  ✓ pgvector 적재 완료: {count}개 (UPSERT)")
            total_chunks += count

        # 4. 최종 검증
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM doc_chunks")
            row = cur.fetchone()
            db_count = row["n"] if row else 0

        print(f"\n✅ 완료: 이번 적재 {total_chunks}개 / DB 전체 {db_count}개")


def main() -> None:
    parser = argparse.ArgumentParser(description="한국어 RAG 코퍼스 적재")
    parser.add_argument("--doc", type=str, default=None, help="특정 doc_id만 적재")
    parser.add_argument(
        "--truncate",
        action="store_true",
        help="적재 전 doc_chunks 테이블 비우기",
    )
    args = parser.parse_args()
    run(target_doc_id=args.doc, truncate=args.truncate)


if __name__ == "__main__":
    main()
