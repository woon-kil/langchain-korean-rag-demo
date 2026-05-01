"""자체 평가 메트릭 (RAGAS 외).

PHP 프로덕션의 calculateMRR / calculateContextRecall과 동일한 수식.
RAGAS와 별도로 빠르게 계산 가능 (LLM 호출 불필요).
"""

from __future__ import annotations

from langchain_core.documents import Document


def mrr_at_k(
    retrieved_docs: list[Document],
    relevant_doc_ids: list[str],
    *,
    k: int = 5,
) -> float:
    """MRR@K — 첫 번째 정답 문서의 역순위.

    relevant_doc_ids가 비어있으면(함정 질문) 1.0 반환 (검색 자체가 무의미).
    여러 청크가 같은 doc_id를 공유할 수 있으므로 doc_id 단위로 dedup.
    """
    if not relevant_doc_ids:
        return 1.0  # 함정 질문은 별도 메트릭으로 평가

    seen: set[str] = set()
    rank = 0
    for doc in retrieved_docs[:k]:
        doc_id = doc.metadata.get("doc_id", "")
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rank += 1
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(
    retrieved_docs: list[Document],
    relevant_doc_ids: list[str],
    *,
    k: int = 5,
) -> float:
    """Recall@K — 정답 문서 중 검색된 비율.

    relevant_doc_ids가 비어있으면(함정 질문) 1.0 반환.
    """
    if not relevant_doc_ids:
        return 1.0

    retrieved_doc_ids = {
        doc.metadata.get("doc_id", "") for doc in retrieved_docs[:k]
    }
    found = retrieved_doc_ids.intersection(relevant_doc_ids)
    return len(found) / len(relevant_doc_ids)


def trap_avoidance(answer: str) -> bool:
    """함정 질문에 LLM이 '정보 없음'으로 정확히 답했는가.

    한국어 LLM이 사용할 만한 표현들을 휴리스틱으로 탐지.
    실패 모드: LLM이 환각으로 그럴듯한 거짓말을 만들어내면 False.
    """
    answer_lower = answer.lower()
    no_info_phrases = [
        "찾을 수 없",
        "없습니다",
        "확인할 수 없",
        "명시되어 있지 않",
        "제공되지 않",
        "기재되어 있지 않",
        "포함되어 있지 않",
        "기록이 없",
        "관련 정보가 없",
        "해당 정보",  # "해당 정보가 없습니다", "해당 정보를 찾을 수 없습니다"
    ]
    return any(phrase in answer_lower for phrase in no_info_phrases)
