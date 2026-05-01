"""RAGAS + 자체 메트릭 통합 평가 스크립트.

사용법:
    uv run python -m evaluate.ragas_eval                       # 전체 평가
    uv run python -m evaluate.ragas_eval --skip-ragas          # 자체 메트릭만 (빠름)
    uv run python -m evaluate.ragas_eval --limit 5             # 5개 질문만 (디버깅)
    uv run python -m evaluate.ragas_eval --tag baseline        # 결과 파일에 태그 부여

평가 절차:
    1. eval_dataset.json 로드
    2. 각 질문에 대해 RAG 체인 실행 → answer + sources 획득
    3. 자체 메트릭 계산: MRR@5, Recall@5, Trap Avoidance
    4. RAGAS 평가: Faithfulness, Answer Relevancy, Context Precision/Recall
    5. 결과를 카테고리/난이도별로 집계
    6. 콘솔 요약 + JSON 파일 저장

PHP 프로덕션과의 비교 (README 비교표용):
- PHP: 평가 메트릭 직접 구현, MSSQL 결과 테이블에 저장
- LangChain: RAGAS 라이브러리 활용 + 자체 메트릭 + JSON 저장
- 트레이드오프: 직접 구현 = 메트릭 자유도 ↑ / RAGAS = 표준 + LLM-as-Judge 자동화
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from evaluate.metrics import mrr_at_k, recall_at_k, trap_avoidance
from src.chain import build_hybrid_retriever, build_rag_chain
from src.config import (
    EMBEDDING_MODEL,
    EVAL_DATASET_PATH,
    EVAL_RESULTS_DIR,
    GENERATION_MODEL,
    OLLAMA_BASE_URL,
    RAGAS_EMBEDDINGS,
    RAGAS_LLM,
)


# ============================================================
# 1단계: 데이터셋 로드
# ============================================================


def load_eval_dataset(limit: int | None = None) -> list[dict[str, Any]]:
    """eval_dataset.json 로드. limit 지정 시 앞 N개만."""
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"]
    if limit:
        items = items[:limit]
    return items


# ============================================================
# 2단계: RAG 체인 실행 → 결과 수집
# ============================================================


def run_rag_pipeline(
    items: list[dict[str, Any]],
    *,
    candidate_k: int = 20,
    final_k: int = 5,
) -> list[dict[str, Any]]:
    """각 질문에 대해 RAG 체인 실행. 결과를 평가용 dict 리스트로 반환.

    반환 형식 (RAGAS + 자체 메트릭 양쪽 호환):
        [
            {
                "id", "question", "answer",
                "ground_truth", "relevant_doc_ids",
                "category", "difficulty", "query_type",
                "contexts": [str, ...],          # RAGAS용
                "retrieved_docs": [Document],    # 자체 메트릭용
                "latency_ms": int,
            },
            ...
        ]
    """
    print(f"\n▶ RAG 체인 빌드 (final_k={final_k}, candidate_k={candidate_k})")
    retriever = build_hybrid_retriever(
        candidate_k=candidate_k,
        final_k=final_k,
    )
    chain, _ = build_rag_chain(retriever=retriever, return_sources=True)

    results: list[dict[str, Any]] = []
    print(f"\n▶ {len(items)}개 질문에 대해 RAG 실행 중...")

    for i, item in enumerate(items, 1):
        question = item["question"]
        t0 = time.perf_counter()

        try:
            output = chain.invoke(question)
            answer = output["answer"]
            docs: list[Document] = output["sources"]
        except Exception as e:
            print(f"  [{i}/{len(items)}] {item['id']} ✗ 실패: {e}")
            answer = f"(체인 실행 실패: {e})"
            docs = []

        latency_ms = int((time.perf_counter() - t0) * 1000)

        result = {
            **item,  # id, question, ground_truth, relevant_doc_ids, category, difficulty, query_type, notes
            "answer": answer,
            "contexts": [d.page_content for d in docs],
            "retrieved_docs": docs,  # RAGAS 후 직렬화 시 제거
            "latency_ms": latency_ms,
        }
        results.append(result)

        print(
            f"  [{i}/{len(items)}] {item['id']} "
            f"({latency_ms}ms) {item['question'][:40]}..."
        )

    return results


# ============================================================
# 3단계: 자체 메트릭 계산
# ============================================================


def compute_custom_metrics(results: list[dict[str, Any]]) -> None:
    """results 각 항목에 자체 메트릭 점수를 in-place로 추가.

    추가되는 키:
    - mrr@5, recall@5  (정답 있는 질문)
    - trap_avoided     (함정 질문)
    """
    for r in results:
        relevant = r["relevant_doc_ids"]
        docs = r["retrieved_docs"]

        if r["query_type"] == "trap":
            r["trap_avoided"] = trap_avoidance(r["answer"])
            r["mrr@5"] = None
            r["recall@5"] = None
        else:
            r["mrr@5"] = mrr_at_k(docs, relevant, k=5)
            r["recall@5"] = recall_at_k(docs, relevant, k=5)
            r["trap_avoided"] = None


# ============================================================
# 4단계: RAGAS 평가
# ============================================================


import re as _re

_SOURCES_SECTION_RE = _re.compile(
    r"\n\s*(?:\*\*)?출처(?:\*\*)?\s*[:：].*",
    _re.DOTALL,
)


def _strip_sources_section(answer: str) -> str:
    """답변 끝의 '출처:' 섹션을 RAGAS Answer Relevancy 평가용으로 제거.

    RAGAS Answer Relevancy는 답변에서 N개 질문을 역생성한 후 원래 질문과
    코사인 유사도를 측정. 답변 끝 '출처: 정보보안 > 비밀번호 관리'가 들어가면
    역생성 질문이 "정보보안 비밀번호 관리는?" 같은 일반형으로 흘러
    원래 질문 "비밀번호는 몇 글자?"와 유사도가 낮아짐.
    원본 답변(retrieved_doc_meta + 화면 출력)은 그대로 보존 — RAGAS에만 영향.
    """
    stripped = _SOURCES_SECTION_RE.sub("", answer).strip()
    return stripped or answer


def run_ragas_evaluation(results: list[dict[str, Any]]) -> dict[str, Any]:
    """RAGAS 평가 실행.

    함정 질문(trap)은 RAGAS에서 제외 — ground_truth가 "정보 없음"이라
    Context Recall/Precision 점수가 의미 없음.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        print(f"  ⚠ RAGAS import 실패: {e}")
        print("  자체 메트릭만 사용. `uv sync`로 ragas 설치 확인 필요.")
        return {}

    # 함정 질문 제외
    valid_results = [r for r in results if r["query_type"] != "trap"]
    if not valid_results:
        return {}

    print(f"\n▶ RAGAS 평가 ({len(valid_results)}개 질문, 함정 제외)")
    print(f"  RAGAS_LLM={RAGAS_LLM}")
    print(f"  RAGAS_EMBEDDINGS={RAGAS_EMBEDDINGS}")

    # RAGAS Dataset 형식으로 변환.
    # answer는 _strip_sources_section()으로 출처 섹션 제거 — Answer Relevancy 노이즈 방지.
    # 사용자 화면 출력 answer는 results[*]["answer"]에 그대로 보존됨.
    ds = Dataset.from_list(
        [
            {
                "question": r["question"],
                "answer": _strip_sources_section(r["answer"]),
                "contexts": r["contexts"],
                "ground_truth": r["ground_truth"],
            }
            for r in valid_results
        ]
    )

    # LLM/Embeddings 설정
    llm, embeddings = _build_ragas_llm_and_embeddings()

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    try:
        scores = ragas_evaluate(
            ds,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
        )
    except Exception as e:
        print(f"  ✗ RAGAS 평가 실패: {e}")
        return {"error": str(e)}

    # 결과 추출 (RAGAS 버전마다 형식이 살짝 다름)
    summary: dict[str, float] = {}
    for metric_name in [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]:
        try:
            val = scores[metric_name]
            if hasattr(val, "__iter__") and not isinstance(val, str):
                # 리스트면 평균
                vals = [v for v in val if v is not None]
                summary[metric_name] = (
                    round(sum(vals) / len(vals), 4) if vals else None
                )
            else:
                summary[metric_name] = round(float(val), 4)
        except (KeyError, TypeError):
            summary[metric_name] = None

    # 질문별 점수도 results에 부착 (가능하면)
    try:
        per_question = scores.to_pandas().to_dict(orient="records")
        for r, q_scores in zip(valid_results, per_question, strict=False):
            r["ragas_per_question"] = {
                k: q_scores.get(k) for k in summary.keys() if k in q_scores
            }
    except Exception:
        pass

    return summary


def _build_ragas_llm_and_embeddings() -> tuple[Any, Any]:
    """RAGAS_LLM/RAGAS_EMBEDDINGS 설정에 따라 LLM/Embeddings 인스턴스 빌드.

    형식:
        ollama:qwen3:32b           → ChatOllama
        openai:gpt-4o-mini         → ChatOpenAI
        ollama:bge-m3              → OllamaEmbeddings
        openai:text-embedding-3-small → OpenAIEmbeddings
    """
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    # ----- LLM -----
    if RAGAS_LLM.startswith("ollama:"):
        model = RAGAS_LLM.removeprefix("ollama:")
        lc_llm = ChatOllama(
            model=model,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
    elif RAGAS_LLM.startswith("openai:"):
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise RuntimeError(
                "RAGAS_LLM에 openai 사용 시 langchain-openai 필요. "
                "`uv add langchain-openai`."
            )
        model = RAGAS_LLM.removeprefix("openai:")
        lc_llm = ChatOpenAI(model=model, temperature=0)
    else:
        raise ValueError(f"지원하지 않는 RAGAS_LLM 형식: {RAGAS_LLM}")

    # ----- Embeddings -----
    if RAGAS_EMBEDDINGS.startswith("ollama:"):
        model = RAGAS_EMBEDDINGS.removeprefix("ollama:")
        lc_emb = OllamaEmbeddings(model=model, base_url=OLLAMA_BASE_URL)
    elif RAGAS_EMBEDDINGS.startswith("openai:"):
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError:
            raise RuntimeError(
                "RAGAS_EMBEDDINGS에 openai 사용 시 langchain-openai 필요."
            )
        model = RAGAS_EMBEDDINGS.removeprefix("openai:")
        lc_emb = OpenAIEmbeddings(model=model)
    else:
        raise ValueError(f"지원하지 않는 RAGAS_EMBEDDINGS 형식: {RAGAS_EMBEDDINGS}")

    return LangchainLLMWrapper(lc_llm), LangchainEmbeddingsWrapper(lc_emb)


# ============================================================
# 5단계: 집계 + 출력
# ============================================================


def aggregate_results(
    results: list[dict[str, Any]],
    ragas_summary: dict[str, Any],
) -> dict[str, Any]:
    """전체/카테고리별/난이도별 점수 집계."""
    # 함정 vs 일반 분리
    normal = [r for r in results if r["query_type"] != "trap"]
    traps = [r for r in results if r["query_type"] == "trap"]

    # 자체 메트릭 평균
    custom = {
        "mrr@5": _avg([r["mrr@5"] for r in normal if r["mrr@5"] is not None]),
        "recall@5": _avg([r["recall@5"] for r in normal if r["recall@5"] is not None]),
        "avg_latency_ms": _avg([r["latency_ms"] for r in results]),
    }

    # 함정 질문 회피율
    if traps:
        trap_score = sum(1 for r in traps if r["trap_avoided"]) / len(traps)
        custom["trap_avoidance_rate"] = round(trap_score, 4)
    else:
        custom["trap_avoidance_rate"] = None

    # 카테고리별 breakdown
    by_category: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "mrr@5": [], "recall@5": []}
    )
    for r in normal:
        cat = r["category"]
        by_category[cat]["count"] += 1
        if r["mrr@5"] is not None:
            by_category[cat]["mrr@5"].append(r["mrr@5"])
        if r["recall@5"] is not None:
            by_category[cat]["recall@5"].append(r["recall@5"])

    category_breakdown = {
        cat: {
            "count": v["count"],
            "mrr@5": _avg(v["mrr@5"]),
            "recall@5": _avg(v["recall@5"]),
        }
        for cat, v in sorted(by_category.items())
    }

    # 난이도별 breakdown
    by_difficulty: dict[int, list[float]] = defaultdict(list)
    for r in normal:
        if r["mrr@5"] is not None:
            by_difficulty[r["difficulty"]].append(r["mrr@5"])
    difficulty_breakdown = {
        f"difficulty_{d}": {"count": len(scores), "mrr@5": _avg(scores)}
        for d, scores in sorted(by_difficulty.items())
    }

    return {
        "custom_metrics": custom,
        "ragas_metrics": ragas_summary,
        "by_category": category_breakdown,
        "by_difficulty": difficulty_breakdown,
        "sample_count": {
            "total": len(results),
            "normal": len(normal),
            "trap": len(traps),
        },
    }


def _avg(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


# ============================================================
# 6단계: 출력
# ============================================================


def print_summary(aggregated: dict[str, Any]) -> None:
    """콘솔에 요약 표 출력."""
    custom = aggregated["custom_metrics"]
    ragas = aggregated["ragas_metrics"]

    print("\n" + "═" * 60)
    print(" 평가 결과 요약")
    print("═" * 60)

    print("\n[자체 메트릭 — 검색 품질]")
    print(f"  MRR@5             : {_fmt(custom['mrr@5'])}  (목표 ≥ 0.70)")
    print(f"  Recall@5          : {_fmt(custom['recall@5'])}  (목표 ≥ 0.80)")
    print(f"  Trap Avoidance    : {_fmt(custom['trap_avoidance_rate'])}  (함정 회피율, 1.0이 만점)")
    print(f"  Avg Latency       : {custom['avg_latency_ms']:.0f}ms")

    if ragas:
        print("\n[RAGAS — 답변 품질]")
        for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            val = ragas.get(metric)
            target = {
                "faithfulness": 0.85,
                "answer_relevancy": 0.75,
                "context_precision": 0.70,
                "context_recall": 0.80,
            }[metric]
            status = "✓" if val and val >= target else "⚠"
            print(f"  {metric:20s}: {_fmt(val)}  (목표 ≥ {target}, {status})")

    print("\n[카테고리별 MRR@5]")
    for cat, v in aggregated["by_category"].items():
        print(f"  {cat:12s} (n={v['count']:>2}) : {_fmt(v['mrr@5'])}")

    print("\n[난이도별 MRR@5]")
    for diff, v in aggregated["by_difficulty"].items():
        print(f"  {diff:14s} (n={v['count']:>2}) : {_fmt(v['mrr@5'])}")

    print()


def _fmt(val: float | None) -> str:
    if val is None:
        return "  N/A "
    return f"{val:.4f}"


def save_results(
    results: list[dict[str, Any]],
    aggregated: dict[str, Any],
    *,
    tag: str | None = None,
) -> Path:
    """결과를 JSON 파일로 저장. retrieved_docs는 직렬화 가능하게 변환."""
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"eval_{timestamp}"
    if tag:
        fname += f"_{tag}"
    fname += ".json"
    output_path = EVAL_RESULTS_DIR / fname

    # retrieved_docs를 직렬화 가능한 형태로 변환
    serializable_results = []
    for r in results:
        item = {k: v for k, v in r.items() if k != "retrieved_docs"}
        item["retrieved_doc_meta"] = [
            {
                "doc_id": d.metadata.get("doc_id"),
                "chunk_idx": d.metadata.get("chunk_idx"),
                "title": d.metadata.get("title"),
                "score": d.metadata.get("score"),
                "retriever_ranks": d.metadata.get("retriever_ranks", {}),
            }
            for d in r["retrieved_docs"]
        ]
        serializable_results.append(item)

    payload = {
        "timestamp": timestamp,
        "tag": tag,
        "config": {
            "generation_model": GENERATION_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "ragas_llm": RAGAS_LLM,
            "ragas_embeddings": RAGAS_EMBEDDINGS,
        },
        "aggregated": aggregated,
        "per_question": serializable_results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return output_path


# ============================================================
# 메인
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS + 자체 메트릭 평가")
    parser.add_argument("--limit", type=int, default=None, help="첫 N개 질문만 평가")
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="RAGAS 평가 건너뛰기 (자체 메트릭만, 빠름)",
    )
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument("--tag", type=str, default=None, help="결과 파일에 부여할 태그")
    args = parser.parse_args()

    print(f"평가 시작 — {datetime.now().isoformat(timespec='seconds')}")

    # 1. 데이터셋 로드
    items = load_eval_dataset(limit=args.limit)
    print(f"평가 질문: {len(items)}개")

    # 2. RAG 실행
    try:
        results = run_rag_pipeline(
            items,
            candidate_k=args.candidate_k,
            final_k=args.final_k,
        )
    except Exception as e:
        print(f"✗ RAG 파이프라인 실행 실패: {e}", file=sys.stderr)
        sys.exit(1)

    # 3. 자체 메트릭
    print("\n▶ 자체 메트릭 계산 (MRR, Recall, Trap)")
    compute_custom_metrics(results)

    # 4. RAGAS
    if args.skip_ragas:
        print("\n▶ RAGAS 평가 SKIP (--skip-ragas)")
        ragas_summary = {}
    else:
        ragas_summary = run_ragas_evaluation(results)

    # 5. 집계
    aggregated = aggregate_results(results, ragas_summary)

    # 6. 출력
    print_summary(aggregated)
    output_path = save_results(results, aggregated, tag=args.tag)
    print(f"✓ 결과 저장: {output_path}")


if __name__ == "__main__":
    main()
