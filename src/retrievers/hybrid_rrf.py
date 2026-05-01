"""Hybrid Retriever — Reciprocal Rank Fusion (RRF) 기반 검색 결합.

이 데모의 핵심 차별화 코드.

원리 (First Principles):
  서로 다른 retriever(Dense/Sparse)는 서로 다른 종류의 쿼리에 강함.
  - Dense (임베딩 검색): "재택 쉴 수 있는 시간" 같은 의미적 쿼리 강함
  - Sparse (BM25): "VPN", "10만원" 같은 정확 키워드 매칭 강함
  하나만 쓰면 한쪽 약점이 그대로 노출됨. 두 결과를 합쳐야 안정적.

  단, 두 retriever의 점수 분포가 완전히 다름 (cosine vs BM25).
  점수 정규화 + 가중합은 분포 가정이 틀어지면 망가짐.
  RRF는 점수 무시, 순위만 사용 → 분포 가정 없이 안정적 결합.

수식:
    RRF_score(d) = Σ  weight_r / (k + rank_r(d))
                  r∈R

PHP 프로덕션과 비교 (README 비교표용):
- 동일: 동일 RRF 수식, 동일 k=60
- 차이: PHP는 array_merge + 직접 루프, Python은 BaseRetriever 상속 + ThreadPool 병렬
- 트레이드오프: 직접 = 디버깅 단순 / 추상화 = LCEL 합성 + 병렬화 자연스러움
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, field_validator


# ============================================================
# 표준 RRF 상수
# ============================================================

# Cormack et al. (2009) 원논문 기준 표준값.
# Microsoft Azure AI Search, Elastic 등 다수 채택.
DEFAULT_RRF_K = 60


# ============================================================
# 유틸: 청크 식별자 정규화
# ============================================================


def _doc_key(doc: Document) -> str:
    """문서를 고유하게 식별하는 키.

    같은 청크가 다른 retriever에서 나왔을 때 동일 문서로 인식해야 함.
    doc_id + chunk_idx로 식별.
    """
    meta = doc.metadata
    doc_id = meta.get("doc_id", "")
    chunk_idx = meta.get("chunk_idx", -1)
    return f"{doc_id}::{chunk_idx}"


# ============================================================
# Hybrid RRF Retriever
# ============================================================


class HybridRRFRetriever(BaseRetriever):
    """Reciprocal Rank Fusion으로 N개 retriever 결과를 결합.

    Args:
        retrievers: 결합할 BaseRetriever 리스트 (보통 [dense, sparse])
        weights: 각 retriever의 가중치. 기본값은 모두 1.0 (동등).
                 None이면 자동으로 모두 1.0으로 설정.
        top_k: 최종 반환할 청크 수
        rrf_k: RRF 상수. 작을수록 상위 순위에 가중치 집중. 기본 60.
        parallel: True면 ThreadPoolExecutor로 retriever 병렬 호출

    Returns (invoke 호출 시):
        List[Document] — 각 Document의 metadata에 RRF 디버깅 정보 추가:
        - "rrf_score": 최종 RRF 점수
        - "retriever_ranks": {retriever_name: rank} (1-based)
        - "retriever_scores": {retriever_name: original_score}
        - 원본 metadata는 첫 번째 발견된 retriever의 것을 사용
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retrievers: list[BaseRetriever]
    weights: list[float] | None = None
    top_k: int = 5
    rrf_k: int = DEFAULT_RRF_K
    parallel: bool = True

    # 각 retriever 식별용 이름. 디버깅/메타데이터에 사용.
    # 미지정 시 metadata.retriever 필드 또는 클래스명에서 자동 도출.
    retriever_names: list[str] | None = Field(default=None)

    @field_validator("retrievers")
    @classmethod
    def _check_retrievers_nonempty(cls, v: list[BaseRetriever]) -> list[BaseRetriever]:
        if not v:
            raise ValueError("retrievers는 최소 1개 이상이어야 합니다.")
        return v

    def model_post_init(self, __context: Any) -> None:
        """가중치/이름 자동 설정."""
        n = len(self.retrievers)

        if self.weights is None:
            self.weights = [1.0] * n
        elif len(self.weights) != n:
            raise ValueError(
                f"weights 길이({len(self.weights)})가 retrievers 수({n})와 다릅니다."
            )

        if self.retriever_names is None:
            self.retriever_names = [
                f"retriever_{i}" for i in range(n)
            ]
        elif len(self.retriever_names) != n:
            raise ValueError(
                f"retriever_names 길이({len(self.retriever_names)})가 retrievers 수({n})와 다릅니다."
            )

    # ============================================================
    # 핵심 RRF 로직
    # ============================================================

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        # 1. 모든 retriever 호출 (병렬 또는 직렬)
        all_results = self._invoke_all_retrievers(query)

        # 2. RRF 점수 계산
        return self._fuse_with_rrf(all_results)

    def _invoke_all_retrievers(self, query: str) -> list[list[Document]]:
        """각 retriever를 호출해 결과 리스트의 리스트를 반환."""
        if self.parallel and len(self.retrievers) > 1:
            with ThreadPoolExecutor(max_workers=len(self.retrievers)) as executor:
                futures = [
                    executor.submit(r.invoke, query) for r in self.retrievers
                ]
                return [f.result() for f in futures]
        else:
            return [r.invoke(query) for r in self.retrievers]

    def _fuse_with_rrf(
        self, all_results: list[list[Document]]
    ) -> list[Document]:
        """N개 retriever 결과 리스트를 RRF로 융합."""
        # doc_key → 누적 정보
        # 한 청크가 여러 retriever에서 나타날 수 있음
        accumulator: dict[str, dict[str, Any]] = {}

        assert self.weights is not None
        assert self.retriever_names is not None

        for r_idx, results in enumerate(all_results):
            r_name = self.retriever_names[r_idx]
            r_weight = self.weights[r_idx]

            for rank, doc in enumerate(results, start=1):  # 1-based rank
                key = _doc_key(doc)

                if key not in accumulator:
                    accumulator[key] = {
                        "doc": doc,           # 첫 번째 발견된 doc 보존
                        "rrf_score": 0.0,
                        "ranks": {},
                        "scores": {},
                    }

                # RRF 가산
                accumulator[key]["rrf_score"] += r_weight / (self.rrf_k + rank)
                accumulator[key]["ranks"][r_name] = rank

                # 원본 점수 보존 (디버깅용)
                if "score" in doc.metadata:
                    accumulator[key]["scores"][r_name] = doc.metadata["score"]

        # 3. RRF 점수 내림차순 정렬
        sorted_entries = sorted(
            accumulator.values(),
            key=lambda e: e["rrf_score"],
            reverse=True,
        )

        # 4. Top-K 추출 + 메타데이터 보강
        final_docs: list[Document] = []
        for entry in sorted_entries[: self.top_k]:
            base_doc = entry["doc"]

            # 새 metadata 객체 생성 (원본 변경 방지)
            new_metadata = {
                **base_doc.metadata,
                "retriever": "hybrid_rrf",
                "rrf_score": round(entry["rrf_score"], 6),
                "retriever_ranks": entry["ranks"],
                "retriever_scores": {
                    k: round(v, 4) for k, v in entry["scores"].items()
                },
            }
            # score 필드는 RRF 점수로 대체 (다운스트림 일관성)
            new_metadata["score"] = entry["rrf_score"]

            final_docs.append(
                Document(
                    page_content=base_doc.page_content,
                    metadata=new_metadata,
                )
            )

        return final_docs


# ============================================================
# 단독 실행: Dense vs BM25 vs Hybrid 비교 CLI
# ============================================================


def _cli() -> None:
    """python -m src.retrievers.hybrid_rrf "쿼리"

    같은 쿼리에 대해 Dense / BM25 / Hybrid RRF 결과를 나란히 출력.
    데모 효과: "왜 Hybrid가 필요한가"를 즉시 시각적으로 보여줌.
    """
    import argparse
    import sys

    from langchain_ollama import OllamaEmbeddings

    from src.config import EMBEDDING_MODEL, OLLAMA_BASE_URL
    from src.retrievers.bm25_retriever import Bm25Retriever
    from src.retrievers.vector_retriever import PgvectorRetriever

    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="각 retriever에서 가져올 후보 수 (RRF 입력)",
    )
    args = parser.parse_args()

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    dense = PgvectorRetriever(embeddings=embeddings, top_k=args.candidate_k)
    sparse = Bm25Retriever(top_k=args.candidate_k)

    hybrid = HybridRRFRetriever(
        retrievers=[dense, sparse],
        retriever_names=["dense", "sparse"],
        top_k=args.top_k,
    )

    try:
        print(f"\n쿼리: {args.query!r}\n")

        print(f"━━━ Dense (Top {args.top_k}) ━━━")
        for i, doc in enumerate(dense.invoke(args.query)[: args.top_k], 1):
            _print_doc(i, doc)

        print(f"\n━━━ BM25 Sparse (Top {args.top_k}) ━━━")
        for i, doc in enumerate(sparse.invoke(args.query)[: args.top_k], 1):
            _print_doc(i, doc)

        print(f"\n━━━ Hybrid RRF (Top {args.top_k}) ━━━")
        for i, doc in enumerate(hybrid.invoke(args.query), 1):
            _print_doc(i, doc, show_rrf=True)

    except Exception as e:
        print(f"✗ 검색 실패: {e}", file=sys.stderr)
        sys.exit(1)


def _print_doc(i: int, doc: Document, *, show_rrf: bool = False) -> None:
    meta = doc.metadata
    path = " > ".join(meta.get("heading_path", []))
    score = meta.get("score", 0.0)

    if show_rrf:
        ranks = meta.get("retriever_ranks", {})
        rank_str = " ".join(f"{k}={v}" for k, v in ranks.items())
        print(f"[{i}] rrf={score:.4f}  ({rank_str})  {meta['title']}")
    else:
        print(f"[{i}] score={score:.4f}  {meta['title']}")

    if path:
        print(f"    └ {path}")
    preview = doc.page_content.split("\n\n", 1)[-1][:120].replace("\n", " ")
    print(f"    {preview}...")
    print()


if __name__ == "__main__":
    _cli()
