"""한국어 그룹웨어 RAG용 Grounded Prompt 템플릿.

설계 원칙 (환각 방지):
1. "제공된 문서에만 근거" 명시 — LLM 일반 지식 차단
2. "모르면 모른다" 허용 — 환각보다 "정보 없음"이 안전
3. 문서 청크에 식별자 [문서 N]을 부여 — 인용 가능
4. 답변 + 출처 섹션 분리 — RAGAS Faithfulness 평가 용이
5. qwen3 /no_think 명시 — RAG는 속도 중요, 추론 부담 적음

PHP 프로덕션과 비교:
- PHP: heredoc 문자열 + str_replace 변수 치환
- LangChain: ChatPromptTemplate (변수 검증, 토큰 예산 추정 가능)
- 프롬프트 본문은 동일 (한국어 명령형 + 명확한 제약)
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# ============================================================
# 시스템 메시지: LLM의 역할과 제약 정의
# ============================================================

SYSTEM_PROMPT = """당신은 한국 기업의 그룹웨어 문서 질의응답 어시스턴트입니다.

핵심 원칙:
1. **반드시 제공된 [참조 문서]의 내용에만 근거하여 답변**합니다.
2. 일반 상식이나 학습된 지식으로 답변을 보충하지 않습니다.
3. 참조 문서에 없는 내용은 "제공된 문서에서 해당 정보를 찾을 수 없습니다"라고 명확히 답합니다.
4. 추측하거나 일반화하지 않으며, 환각(hallucination)을 절대 만들지 않습니다.

답변 형식:
- 명확하고 간결한 한국어로 답변
- 근거가 되는 문서를 [문서 N] 형식으로 인용
- 답변 끝에 "출처:" 섹션을 두고 사용한 [문서 N]의 제목 나열

/no_think"""


# ============================================================
# 사용자 메시지 템플릿
# ============================================================

USER_PROMPT_TEMPLATE = """[참조 문서]
{context}

[질문]
{question}

[답변]"""


# ============================================================
# 메인 프롬프트 템플릿
# ============================================================

GROUNDED_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("user", USER_PROMPT_TEMPLATE),
    ]
)


# ============================================================
# 컨텍스트 포맷터: 검색 문서 → [문서 N] 형식 텍스트
# ============================================================


def format_context(documents: list[Document]) -> str:
    """검색된 Document 리스트를 LLM이 인용 가능한 형식으로 포맷.

    출력 예시:
        [문서 1] 연차 휴가 운영 규정 > 3. 연차 신청 절차
        연차 사용 희망일 최소 3영업일 전까지 그룹웨어...

        [문서 2] 재택근무 운영 규정 > 4. 코어타임 및 연락 의무
        재택근무 시 코어타임은 오전 10시부터...

    이 형식의 효과:
    - LLM이 [문서 N]을 그대로 답변에 인용하기 쉬움
    - heading_path가 명시되어 어느 섹션의 정보인지 LLM이 인지
    - 청크 시작의 [헤딩 경로] prefix가 중복되지만, 의도된 강조 (Lost-in-the-Middle 방어)
    """
    if not documents:
        return "(참조 문서 없음)"

    blocks: list[str] = []
    for i, doc in enumerate(documents, start=1):
        meta = doc.metadata
        title = meta.get("title", "(제목 없음)")
        path = meta.get("heading_path") or []
        path_str = " > ".join(path) if path else title

        # 본문에서 청킹 시 추가된 [헤딩 경로] prefix는 중복이라 제거
        body = doc.page_content
        if body.startswith("["):
            # "[연차 휴가 운영 규정 > ...]\n\n본문" 형태에서 prefix 제거
            newline_idx = body.find("\n\n")
            if newline_idx > 0 and "]" in body[:newline_idx]:
                body = body[newline_idx + 2 :]

        blocks.append(f"[문서 {i}] {path_str}\n{body}")

    return "\n\n".join(blocks)
