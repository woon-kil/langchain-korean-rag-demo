"""pgvector 기반 Dense Retriever (LangChain BaseRetriever 구현).

설계 결정:
- LangChain `BaseRetriever`를 상속해 LCEL 파이프라인과 자연스럽게 합성 가능
- 쿼리 임베딩은 `OllamaEmbeddings` 사용 (프레임워크 추상화 활용)
- 메타데이터 필터링 지원 → 공고의 "데이터 분석형/문서처리형 Agent"에 어필
- HNSW 인덱스의 ef_search 파라미터를 동적 조정 가능 (정확도 vs 속도 튜닝)

PHP 프로덕션과의 비교 (README 비교표용):
- 동일: 임베딩 모델 bge-m3, pgvector cosine, HNSW 인덱스
- 차이: PHP는 PDO + raw SQL, Python은 LangChain BaseRetriever 추상화
- 트레이드오프: 직접 SQL = 디버깅/튜닝 자유 / Retriever 추상화 = LCEL 합성 용이
"""

from __future__ import annotations

import json
from typing import Any

import psycopg
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pgvector.psycopg import register_vector
from pydantic import ConfigDict, Field

from src.config import PG_DSN


class PgvectorRetriever(BaseRetriever):
    """pgvector + bge-m3 임베딩 기반 Dense Retriever.

    Args:
        embeddings: 쿼리 임베딩에 사용할 LangChain Embeddings 인스턴스
                    (보통 OllamaEmbeddings(model="bge-m3"))
        top_k: 반환할 청크 수. Hybrid 검색 입력으로 쓸 거면 보통 20.
        ef_search: HNSW 검색 시 후보 풀 크기. 클수록 정확하지만 느림.
                   None이면 PostgreSQL 기본값 사용.
        filter_category: 메타데이터 카테고리 필터 (예: "hr", "finance")
        filter_doc_ids: 특정 doc_id 리스트로 제한
        pg_dsn: PostgreSQL 접속 문자열. 기본값은 src.config에서 로드.

    Returns (invoke 호출 시):
        List[Document] — 각 Document는:
        - page_content: 청크 텍스트 (헤딩 경로 prefix 포함)
        - metadata: {
            "doc_id": str, "chunk_idx": int, "title": str,
            "score": float (cosine similarity, 1=완전일치),
            "heading_path": list[str], "category": str, ...
          }
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    embeddings: Embeddings
    top_k: int = 20
    ef_search: int | None = None
    filter_category: str | None = None
    filter_doc_ids: list[str] | None = None
    pg_dsn: str = Field(default=PG_DSN)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        # 1. 쿼리 임베딩
        query_vec = self.embeddings.embed_query(query)

        # 2. SQL 동적 구성: WHERE 절에 메타데이터 필터 추가
        where_clauses: list[str] = []
        params: list[Any] = []

        if self.filter_category:
            where_clauses.append("metadata->>'category' = %s")
            params.append(self.filter_category)

        if self.filter_doc_ids:
            where_clauses.append("doc_id = ANY(%s)")
            params.append(self.filter_doc_ids)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        # cosine distance를 score(=1-distance)로 변환해 큰 값일수록 유사하도록
        sql = f"""
            SELECT
                doc_id,
                chunk_idx,
                title,
                chunk_text,
                metadata,
                1 - (embedding <=> %s::vector) AS score
            FROM doc_chunks
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        # query_vec를 두 번 바인딩 (SELECT 절 + ORDER BY 절)
        all_params = [query_vec, *params, query_vec, self.top_k]

        # 3. 실행
        with psycopg.connect(self.pg_dsn) as conn:
            register_vector(conn)
            if self.ef_search is not None:
                # 트랜잭션 단위로만 적용 (다른 세션 영향 없음)
                with conn.cursor() as cur:
                    cur.execute("SET LOCAL hnsw.ef_search = %s", (self.ef_search,))

            with conn.cursor() as cur:
                cur.execute(sql, all_params)
                rows = cur.fetchall()

        # 4. Document 변환
        documents: list[Document] = []
        for row in rows:
            doc_id, chunk_idx, title, chunk_text, metadata, score = row

            # metadata가 jsonb면 dict, str로 오면 파싱
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            elif metadata is None:
                metadata = {}

            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "doc_id": doc_id,
                        "chunk_idx": chunk_idx,
                        "title": title,
                        "score": float(score),
                        "retriever": "pgvector_dense",
                        **metadata,
                    },
                )
            )
        return documents


# ============================================================
# 단독 실행: 빠른 검증용 CLI
# ============================================================


def _cli() -> None:
    """python -m src.retrievers.vector_retriever "쿼리" 형태로 빠른 검증."""
    import argparse
    import sys

    from langchain_ollama import OllamaEmbeddings

    from src.config import EMBEDDING_MODEL, OLLAMA_BASE_URL

    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str, help="검색 쿼리")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--category", type=str, default=None)
    args = parser.parse_args()

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    retriever = PgvectorRetriever(
        embeddings=embeddings,
        top_k=args.top_k,
        filter_category=args.category,
    )

    try:
        docs = retriever.invoke(args.query)
    except Exception as e:
        print(f"✗ 검색 실패: {e}", file=sys.stderr)
        print(
            "  pgvector 컨테이너 실행 + ingest.py 적재가 선행되어야 합니다.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\n쿼리: {args.query!r}")
    if args.category:
        print(f"필터: category={args.category}")
    print(f"검색 결과 (Top {len(docs)}):\n")

    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        path = " > ".join(meta.get("heading_path", []))
        print(f"[{i}] score={meta['score']:.4f}  {meta['title']}")
        if path:
            print(f"    └ {path}")
        # 본문 미리보기 (첫 줄의 prefix는 빼고 깔끔하게)
        preview = doc.page_content.split("\n\n", 1)[-1][:120].replace("\n", " ")
        print(f"    {preview}...")
        print()


if __name__ == "__main__":
    _cli()
