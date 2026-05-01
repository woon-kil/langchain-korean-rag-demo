"""RAG LCEL 파이프라인 조립.

전체 흐름:
    질문 → Hybrid Retriever(Dense + BM25 + RRF) → Grounded Prompt → LLM → 답변

LCEL의 가치:
- `|` 연산자로 컴포넌트를 함수처럼 합성
- 자동 병렬화, 자동 스트리밍, 자동 트레이싱(LangSmith) 지원
- 동일 파이프라인을 동기/비동기/배치로 동일 코드로 호출

PHP 프로덕션과 비교 (README 비교표용):
- PHP: 각 단계를 함수로 호출하고 결과를 다음 함수에 전달 (수동 합성)
- LCEL: `retriever | format | prompt | llm | parser` 한 줄
- 트레이드오프: 직접 호출 = 디버깅 명시적 / LCEL = 합성/스트리밍/배치 자유
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.config import EMBEDDING_MODEL, GENERATION_MODEL, OLLAMA_BASE_URL
from src.prompts import GROUNDED_PROMPT, format_context
from src.retrievers.bm25_retriever import Bm25Retriever
from src.retrievers.hybrid_rrf import HybridRRFRetriever
from src.retrievers.vector_retriever import PgvectorRetriever


# ============================================================
# 컴포넌트 빌더
# ============================================================


def build_hybrid_retriever(
    *,
    candidate_k: int = 20,
    final_k: int = 5,
    weights: list[float] | None = None,
) -> HybridRRFRetriever:
    """Dense + BM25 → Hybrid RRF Retriever 생성.

    Args:
        candidate_k: 각 retriever에서 후보로 가져올 청크 수 (RRF 입력)
        final_k: RRF 후 최종 반환할 청크 수
        weights: [dense_weight, sparse_weight]. None이면 동등.
    """
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

    dense = PgvectorRetriever(embeddings=embeddings, top_k=candidate_k)
    sparse = Bm25Retriever(top_k=candidate_k)

    return HybridRRFRetriever(
        retrievers=[dense, sparse],
        retriever_names=["dense", "sparse"],
        weights=weights,
        top_k=final_k,
        parallel=True,
    )


def build_llm(*, temperature: float = 0.0) -> ChatOllama:
    """답변 생성용 LLM 생성.

    temperature=0: 같은 입력에 같은 답변 → RAGAS 평가 재현성 ↑
    """
    return ChatOllama(
        model=GENERATION_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )


# ============================================================
# 메인 파이프라인 빌더
# ============================================================


def build_rag_chain(
    *,
    retriever: BaseRetriever | None = None,
    llm: ChatOllama | None = None,
    return_sources: bool = True,
) -> tuple[Runnable, BaseRetriever]:
    """전체 RAG 체인 조립.

    Args:
        retriever: 사용할 retriever. None이면 기본 hybrid 생성.
        llm: 사용할 LLM. None이면 기본 ChatOllama 생성.
        return_sources: True면 답변 + 출처 문서를 dict로 반환.
                        False면 답변 텍스트만 반환.

    Returns:
        (chain, retriever) 튜플.
        retriever를 별도로 반환하는 이유: RAGAS 평가가 retriever를 직접 호출 필요.

    사용 예:
        chain, retriever = build_rag_chain()
        result = chain.invoke("연차 신청 어떻게 해?")
        # return_sources=True 시:
        #   result == {"answer": "...", "sources": [Document, Document, ...]}
        # return_sources=False 시:
        #   result == "..."

    LCEL 파이프라인 구조:
        {question} → {context, question, sources} → prompt → llm → parser → 결과
    """
    if retriever is None:
        retriever = build_hybrid_retriever()
    if llm is None:
        llm = build_llm()

    # ----- 1단계: 검색 + 컨텍스트 포맷 -----
    # 입력: 사용자 질문 (str)
    # 출력: dict with {"context": str, "question": str, "sources": list[Document]}

    def retrieve_and_format(question: str) -> dict[str, Any]:
        docs: list[Document] = retriever.invoke(question)
        return {
            "context": format_context(docs),
            "question": question,
            "sources": docs,
        }

    retrieval_step = RunnableLambda(retrieve_and_format)

    # ----- 2단계: 프롬프트 → LLM → 텍스트 파서 -----
    # 입력: dict with {"context", "question"}
    # 출력: 답변 텍스트
    generation_chain: Runnable = GROUNDED_PROMPT | llm | StrOutputParser()

    # ----- 3단계: 최종 결과 조립 -----
    if return_sources:
        # generation_chain의 입력은 {"context", "question"}만 필요하지만
        # 우리는 sources도 결과에 포함시키고 싶음.
        # → RunnablePassthrough.assign으로 answer를 추가하면서 기존 dict 유지
        chain = retrieval_step | RunnablePassthrough.assign(
            answer=generation_chain
        ) | RunnableLambda(
            lambda x: {"answer": x["answer"], "sources": x["sources"]}
        )
    else:
        chain = retrieval_step | generation_chain

    return chain, retriever


# ============================================================
# 단독 실행: 빠른 검증용 CLI
# ============================================================


def _cli() -> None:
    """python -m src.chain "질문" 형태로 빠른 검증."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="RAG 체인 단독 실행")
    parser.add_argument("question", type=str, help="질문")
    parser.add_argument("-k", "--final-k", type=int, default=5)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="각 retriever에서 후보로 가져올 수",
    )
    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="답변만 출력 (출처 문서 표시 안 함)",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="LLM에 들어간 컨텍스트도 출력 (디버깅용)",
    )
    args = parser.parse_args()

    retriever = build_hybrid_retriever(
        candidate_k=args.candidate_k,
        final_k=args.final_k,
    )
    chain, _ = build_rag_chain(retriever=retriever, return_sources=True)

    try:
        if args.show_context:
            # 컨텍스트 디버깅용: retriever 결과 먼저 표시
            docs = retriever.invoke(args.question)
            context = format_context(docs)
            print("━━━ LLM에 전달된 컨텍스트 ━━━")
            print(context)
            print()
            print("━━━ 답변 생성 중... ━━━")

        result = chain.invoke(args.question)
    except Exception as e:
        print(f"✗ 체인 실행 실패: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\n질문: {args.question}\n")
    print(f"답변:\n{result['answer']}\n")

    if not args.no_sources:
        print("━━━ 검색된 출처 문서 ━━━")
        for i, doc in enumerate(result["sources"], 1):
            meta = doc.metadata
            path = " > ".join(meta.get("heading_path", []))
            score = meta.get("score", 0.0)
            ranks = meta.get("retriever_ranks", {})
            rank_str = " ".join(f"{k}={v}" for k, v in ranks.items())
            print(f"[{i}] rrf={score:.4f}  ({rank_str})  {meta['title']}")
            if path:
                print(f"    └ {path}")


if __name__ == "__main__":
    _cli()
