"""한국어 BM25 Sparse Retriever (LangChain BaseRetriever 구현).

설계 결정:
- kiwipiepy로 형태소 분석 후 의미 있는 토큰(명사/동사/형용사/외국어/숫자)만 사용
- rank_bm25 메모리 상주 방식 (DB에서 매번 재구축, 90청크 규모에선 즉시)
- 프로세스 단위 싱글톤 캐시로 재사용 → 매 쿼리마다 인덱스 재구축 방지

PHP 프로덕션과의 비교 (README 비교표용):
- PHP: PostgreSQL FTS (`to_tsvector` + `ts_rank`), DB 통합 + 디스크 영속
- Python: rank_bm25 메모리 + kiwipiepy 형태소 분석, 한국어 처리 자유도 ↑
- 의도적 차이: "두 sparse 방식의 트레이드오프 분석" (README 분석 포인트)
"""

from __future__ import annotations

import json
import threading
from typing import Any

import psycopg
from kiwipiepy import Kiwi
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field
from rank_bm25 import BM25Okapi

from src.config import PG_DSN


# ============================================================
# 한국어 토크나이저 (모듈 레벨 싱글톤)
# Kiwi 인스턴스는 무겁기 때문에 한 번만 생성하고 재사용.
# ============================================================

_kiwi_lock = threading.Lock()
_kiwi: Kiwi | None = None


def _get_kiwi() -> Kiwi:
    global _kiwi
    if _kiwi is None:
        with _kiwi_lock:
            if _kiwi is None:
                _kiwi = Kiwi()
    return _kiwi


# 의미 있는 품사만 보존
# NN* = 명사(NNG/NNP/NNB), VV = 동사 어간, VA = 형용사 어간,
# SL = 외국어(VPN, AI 등), SN = 숫자, SH = 한자, NR = 수사(만, 천, 십)
_USEFUL_POS_PREFIXES = ("NN", "VV", "VA", "SL", "SN", "SH", "NR")


def korean_tokenize(text: str) -> list[str]:
    """한국어 텍스트를 BM25용 토큰 리스트로 변환.

    전략:
    1. 형태소 분석 후 의미 있는 품사만 필터
    2. 동사/형용사는 어간(form) 사용 (예: '신청하' → '신청')
    3. 1글자 NNG(일반명사)는 노이즈 가능성 높아 제외 (단, NNB/NR/SN/SL은 1글자도 보존)
    4. 원본 어절(공백 분할 후 조사 제거)도 추가 → "결재선" 같은 복합어 매칭 보강

    한국어 형태소 분석 한계 보완:
    - "결재선" → 형태소상 "결재 + 선"으로 쪼개져 매칭 약화
    - 어절(예: "결재선이") 자체도 토큰에 추가하면, 청크와 쿼리 양쪽에서 동일 처리되어
      복합 명사 매칭이 BM25 점수에 자연스럽게 반영됨
    """
    kiwi = _get_kiwi()
    result = kiwi.tokenize(text)

    tokens: list[str] = []
    for tok in result:
        pos = tok.tag
        if not any(pos.startswith(p) for p in _USEFUL_POS_PREFIXES):
            continue

        form = tok.form
        # 1글자 일반명사(NNG/NNP)만 제외. NNB("원", "월"), NR("만"), SN, SL은 보존.
        if len(form) == 1 and (pos.startswith("NNG") or pos.startswith("NNP")):
            continue
        tokens.append(form.lower())

    # 보너스: 원본 어절도 추가 (조사 제거 후 길이 2 이상만)
    # 형태소가 너무 잘게 쪼개진 복합어를 BM25 점수에 반영하기 위함
    for word in text.split():
        # 한글/영문/숫자만 남기고 조사/특수문자 제거
        cleaned = "".join(c for c in word if c.isalnum())
        if len(cleaned) >= 2:
            tokens.append(cleaned.lower())

    return tokens


# ============================================================
# BM25 인덱스 (프로세스 단위 캐시)
# ============================================================


class _Bm25Index:
    """청크 전체에 대한 BM25 인덱스 + 메타데이터.

    DB에서 청크를 한 번만 로드하고 메모리에 유지.
    여러 쿼리에 걸쳐 재사용 → 매 쿼리마다 재구축 방지.
    """

    def __init__(self, pg_dsn: str) -> None:
        self.pg_dsn = pg_dsn
        self._lock = threading.Lock()
        self._bm25: BM25Okapi | None = None
        self._docs: list[dict[str, Any]] = []
        self._row_count_at_build: int = 0

    def _build(self) -> None:
        """DB에서 모든 청크를 로드 + 토큰화 + BM25Okapi 빌드."""
        sql = """
            SELECT doc_id, chunk_idx, title, chunk_text, metadata
            FROM doc_chunks
            ORDER BY doc_id, chunk_idx
        """
        with psycopg.connect(self.pg_dsn) as conn, conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

        self._docs = []
        corpus_tokens: list[list[str]] = []
        for doc_id, chunk_idx, title, chunk_text, metadata in rows:
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            elif metadata is None:
                metadata = {}
            self._docs.append(
                {
                    "doc_id": doc_id,
                    "chunk_idx": chunk_idx,
                    "title": title,
                    "chunk_text": chunk_text,
                    "metadata": metadata,
                }
            )
            corpus_tokens.append(korean_tokenize(chunk_text))

        if not corpus_tokens:
            raise RuntimeError(
                "doc_chunks 테이블이 비어있습니다. `python -m src.ingest`를 먼저 실행하세요."
            )

        self._bm25 = BM25Okapi(corpus_tokens)
        self._row_count_at_build = len(self._docs)

    def ensure_built(self, *, force_rebuild: bool = False) -> None:
        """인덱스가 빌드되어 있지 않으면 빌드. 멀티스레드 안전."""
        if self._bm25 is not None and not force_rebuild:
            return
        with self._lock:
            if self._bm25 is None or force_rebuild:
                self._build()

    def search(
        self,
        query: str,
        top_k: int,
        *,
        filter_category: str | None = None,
        filter_doc_ids: list[str] | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """쿼리에 대한 Top-K BM25 결과 반환. (doc_dict, score) 튜플 리스트."""
        self.ensure_built()
        assert self._bm25 is not None  # for type checker

        query_tokens = korean_tokenize(query)
        if not query_tokens:
            # 쿼리에 의미 토큰이 없으면 결과 없음 (예: "그것이?" 같은 의미 없는 쿼리)
            return []

        scores = self._bm25.get_scores(query_tokens)

        # 필터 + 정렬
        candidates: list[tuple[int, float]] = []
        for idx, score in enumerate(scores):
            doc = self._docs[idx]

            if filter_category and doc["metadata"].get("category") != filter_category:
                continue
            if filter_doc_ids and doc["doc_id"] not in filter_doc_ids:
                continue

            if score > 0:  # BM25 점수 0은 매칭 토큰 0개라 의미 없음
                candidates.append((idx, float(score)))

        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[:top_k]
        return [(self._docs[idx], score) for idx, score in top]


# 프로세스 단위 싱글톤
_index_lock = threading.Lock()
_global_index: _Bm25Index | None = None


def _get_index(pg_dsn: str) -> _Bm25Index:
    global _global_index
    if _global_index is None or _global_index.pg_dsn != pg_dsn:
        with _index_lock:
            if _global_index is None or _global_index.pg_dsn != pg_dsn:
                _global_index = _Bm25Index(pg_dsn)
    return _global_index


def rebuild_index(pg_dsn: str = PG_DSN) -> None:
    """인덱스를 강제 재빌드 (ingest 후 호출)."""
    idx = _get_index(pg_dsn)
    idx.ensure_built(force_rebuild=True)


# ============================================================
# LangChain BaseRetriever 구현
# ============================================================


class Bm25Retriever(BaseRetriever):
    """한국어 BM25 Sparse Retriever.

    Args:
        top_k: 반환할 청크 수
        filter_category: 메타데이터 카테고리 필터
        filter_doc_ids: 특정 doc_id 리스트로 제한
        pg_dsn: PostgreSQL 접속 문자열 (인덱스 빌드용 청크 로드)

    LangChain `BM25Retriever`(community)를 쓰지 않은 이유:
    - 그쪽은 영어 기본 토크나이저(공백 분할). 한국어에선 무용
    - 우리는 kiwipiepy로 형태소 단위 토큰화 필요
    - 결과적으로 직접 구현이 한국어에 훨씬 적합
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    top_k: int = 20
    filter_category: str | None = None
    filter_doc_ids: list[str] | None = None
    pg_dsn: str = Field(default=PG_DSN)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        index = _get_index(self.pg_dsn)
        results = index.search(
            query,
            top_k=self.top_k,
            filter_category=self.filter_category,
            filter_doc_ids=self.filter_doc_ids,
        )

        documents: list[Document] = []
        for doc_dict, score in results:
            documents.append(
                Document(
                    page_content=doc_dict["chunk_text"],
                    metadata={
                        "doc_id": doc_dict["doc_id"],
                        "chunk_idx": doc_dict["chunk_idx"],
                        "title": doc_dict["title"],
                        "score": score,
                        "retriever": "bm25_sparse",
                        **doc_dict["metadata"],
                    },
                )
            )
        return documents


# ============================================================
# 단독 실행: 빠른 검증용 CLI
# ============================================================


def _cli() -> None:
    """python -m src.retrievers.bm25_retriever "쿼리" """
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument(
        "--show-tokens",
        action="store_true",
        help="쿼리/문서 토큰화 결과를 함께 출력 (디버깅용)",
    )
    args = parser.parse_args()

    if args.show_tokens:
        tokens = korean_tokenize(args.query)
        print(f"쿼리 토큰화: {tokens}")
        print()

    retriever = Bm25Retriever(
        top_k=args.top_k,
        filter_category=args.category,
    )
    try:
        docs = retriever.invoke(args.query)
    except Exception as e:
        print(f"✗ 검색 실패: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"쿼리: {args.query!r}")
    if args.category:
        print(f"필터: category={args.category}")
    print(f"검색 결과 (Top {len(docs)}):\n")

    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        path = " > ".join(meta.get("heading_path", []))
        print(f"[{i}] score={meta['score']:.4f}  {meta['title']}")
        if path:
            print(f"    └ {path}")
        preview = doc.page_content.split("\n\n", 1)[-1][:120].replace("\n", " ")
        print(f"    {preview}...")
        print()


if __name__ == "__main__":
    _cli()
