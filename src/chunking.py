"""헤딩 인지(Heading-Aware) 마크다운 청킹.

전략:
1. ##/### 헤딩 단위로 1차 분할
2. CHUNK_MIN_CHARS 미만 청크는 다음 청크와 병합
3. CHUNK_MAX_CHARS 초과 청크는 문단 단위로 재분할 (오버랩 적용)
4. 각 청크에 부모 헤딩 경로(breadcrumb) 메타데이터 부착

PHP 프로덕션 비교용 의사 코드:
    $sections = preg_split('/^##/m', $markdown);
    foreach ($sections as $section) { ... 동일 로직 ... }
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.config import CHUNK_MAX_CHARS, CHUNK_MIN_CHARS, CHUNK_OVERLAP_CHARS


@dataclass
class Chunk:
    """청크 1개. ingest.py가 pgvector에 INSERT할 단위."""

    text: str                                  # 본문 (헤딩 경로 prefix 포함)
    chunk_idx: int                             # 문서 내 순서 (0-based)
    heading_path: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ----- 정규식 -----
# `# 제목`은 문서 타이틀이므로 doc_title 인자로 받음. 본 청킹에서는 ##부터 인식.
_HEADING_RE = re.compile(r"^(#{2,6})\s+(.+?)\s*$", re.MULTILINE)
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")  # 빈 줄 = 문단 경계


def chunk_markdown(markdown: str, doc_title: str | None = None) -> list[Chunk]:
    """마크다운 텍스트를 청크 리스트로 분할.

    Args:
        markdown: 원본 마크다운 텍스트
        doc_title: 문서 최상위 제목 (제공 시 모든 헤딩 경로의 루트로 prefix됨)

    Returns:
        Chunk 리스트 (chunk_idx 순서대로)
    """
    sections = _split_by_heading(markdown)
    sections = _merge_short_sections(sections)
    chunks: list[Chunk] = []

    for section in sections:
        path = section["heading_path"]
        if doc_title and (not path or path[0] != doc_title):
            path = [doc_title, *path]

        body = section["body"].strip()
        if not body:
            continue

        if len(body) <= CHUNK_MAX_CHARS:
            chunks.append(_make_chunk(body, path, len(chunks)))
        else:
            # 너무 긴 섹션은 문단 단위로 재분할 + 오버랩
            for piece in _split_long_section(body):
                chunks.append(_make_chunk(piece, path, len(chunks)))

    return chunks


# ============================================================
# 내부 헬퍼
# ============================================================


def _split_by_heading(markdown: str) -> list[dict[str, Any]]:
    """## / ### 헤딩 기준으로 마크다운을 분할.

    Returns:
        [{"heading_path": [str, ...], "body": str}, ...]
        body에는 헤딩 본인의 텍스트도 포함시킴 (검색 시 헤딩이 매칭 신호가 되도록)
    """
    sections: list[dict[str, Any]] = []
    matches = list(_HEADING_RE.finditer(markdown))

    if not matches:
        # 헤딩이 전혀 없는 문서는 통째로 1개 섹션
        return [{"heading_path": [], "body": markdown.strip()}]

    # 첫 헤딩 이전의 머리말(있으면)
    if matches[0].start() > 0:
        preamble = markdown[: matches[0].start()].strip()
        if preamble:
            sections.append({"heading_path": [], "body": preamble})

    # 헤딩 스택: depth(1~6) → 텍스트
    heading_stack: dict[int, str] = {}

    for i, m in enumerate(matches):
        # `##` = depth 1 (최상위 섹션), `###` = depth 2, ...
        # # 제목은 _HEADING_RE에서 제외했으므로 신경쓰지 않음
        depth = len(m.group(1)) - 1
        heading_text = m.group(2).strip()

        # 현재 헤딩보다 깊은 항목들 스택에서 제거
        for d in list(heading_stack.keys()):
            if d >= depth:
                del heading_stack[d]
        heading_stack[depth] = heading_text

        # 이 섹션의 body = 이 헤딩 줄 + 다음 헤딩 직전까지
        body_start = m.start()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        body = markdown[body_start:body_end].rstrip()

        path = [heading_stack[d] for d in sorted(heading_stack.keys())]
        sections.append({"heading_path": path, "body": body})

    return sections


def _merge_short_sections(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """CHUNK_MIN_CHARS 미만 섹션을 다음 섹션과 병합.

    같은 부모 헤딩(첫 번째 path 요소)을 공유할 때만 병합.
    그렇지 않으면 그대로 둠 (별도 청크여도 짧으면 어쩔 수 없음).
    """
    if not sections:
        return sections

    merged: list[dict[str, Any]] = []
    buffer: dict[str, Any] | None = None

    for sec in sections:
        if buffer is None:
            buffer = dict(sec)
            continue

        # buffer가 짧으면 다음과 병합 시도
        # - buffer가 머리말(heading_path 비어있음)이면 무조건 병합
        # - 그 외에는 같은 최상위 섹션 공유 시에만 병합
        is_preamble = not buffer["heading_path"]
        same_root = (
            buffer["heading_path"]
            and sec["heading_path"]
            and buffer["heading_path"][0] == sec["heading_path"][0]
        )
        if len(buffer["body"]) < CHUNK_MIN_CHARS and (is_preamble or same_root):
            buffer["body"] = buffer["body"] + "\n\n" + sec["body"]
            # 머리말이 다른 섹션과 병합될 때는 뒤 섹션의 heading_path를 채택
            if is_preamble:
                buffer["heading_path"] = sec["heading_path"]
        else:
            merged.append(buffer)
            buffer = dict(sec)

    if buffer is not None:
        merged.append(buffer)
    return merged


def _split_long_section(body: str) -> list[str]:
    """CHUNK_MAX_CHARS 초과 섹션을 문단 단위로 재분할 + 오버랩.

    문단 경계(빈 줄)를 우선하고, 그래도 청크가 너무 길면 문장 경계로.
    """
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(body) if p.strip()]
    pieces: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= CHUNK_MAX_CHARS:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                pieces.append(current)
            # 새 청크 시작 시 이전 꼬리를 오버랩으로 가져옴
            if pieces and CHUNK_OVERLAP_CHARS > 0:
                tail = pieces[-1][-CHUNK_OVERLAP_CHARS:]
                current = f"{tail}\n\n{para}"
            else:
                current = para

            # 단일 문단이 CHUNK_MAX_CHARS를 초과하는 극단적 경우 → 강제 슬라이스
            while len(current) > CHUNK_MAX_CHARS:
                pieces.append(current[:CHUNK_MAX_CHARS])
                current = current[CHUNK_MAX_CHARS - CHUNK_OVERLAP_CHARS :]

    if current:
        pieces.append(current)
    return pieces


def _make_chunk(body: str, heading_path: list[str], idx: int) -> Chunk:
    """청크에 헤딩 경로 prefix를 붙여 검색 컨텍스트 강화.

    예: "[연차 휴가 운영 규정 > 3. 연차 신청 절차]\n\n연차 사용 희망일..."

    이 prefix가 있으면 임베딩에 헤딩 정보가 반영되어
    "연차 신청 절차" 쿼리에 더 잘 매칭됨.
    """
    if heading_path:
        prefix = "[" + " > ".join(heading_path) + "]"
        text = f"{prefix}\n\n{body}"
    else:
        text = body

    return Chunk(
        text=text,
        chunk_idx=idx,
        heading_path=list(heading_path),
        metadata={
            "heading_path": list(heading_path),
            "char_count": len(text),
        },
    )
