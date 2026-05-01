"""청킹 결과를 시각적으로 확인하는 디버그 스크립트.

사용법:
    uv run python -m scripts.verify_chunking                # 전체 통계
    uv run python -m scripts.verify_chunking --doc hr_annual_leave   # 특정 문서 상세

Ollama, PostgreSQL 없이도 실행 가능. 청킹 파라미터 튜닝 시 유용.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# 프로젝트 루트를 path에 추가 (스크립트 단독 실행 시)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import chunk_markdown
from src.config import CORPUS_DIR, MANIFEST_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", type=str, default=None, help="특정 doc_id 상세")
    args = parser.parse_args()

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    if args.doc:
        # 특정 문서의 모든 청크를 자세히 출력
        doc = next(
            (d for d in manifest["documents"] if d["doc_id"] == args.doc), None
        )
        if not doc:
            print(f"✗ doc_id '{args.doc}' 없음")
            return

        path = CORPUS_DIR / doc["filename"]
        with open(path, encoding="utf-8") as f:
            md = f.read()
        chunks = chunk_markdown(md, doc_title=doc["title"])

        print(f"# {doc['title']} ({len(chunks)}개 청크)")
        print()
        for c in chunks:
            print(f"## Chunk {c.chunk_idx} ({len(c.text)}자)")
            print(f"path: {' > '.join(c.heading_path)}")
            print()
            print(c.text)
            print()
            print("-" * 60)
            print()
        return

    # 전체 통계
    print(f"{'doc_id':<30} {'청크':>6} {'평균':>6} {'min':>5} {'max':>5}")
    print("-" * 60)
    total_chunks = 0
    total_chars = 0
    for doc in manifest["documents"]:
        path = CORPUS_DIR / doc["filename"]
        with open(path, encoding="utf-8") as f:
            md = f.read()
        chunks = chunk_markdown(md, doc_title=doc["title"])
        sizes = [len(c.text) for c in chunks]
        avg = sum(sizes) // len(sizes)
        total_chunks += len(chunks)
        total_chars += sum(sizes)
        print(
            f"{doc['doc_id']:<30} {len(chunks):>6} {avg:>6} "
            f"{min(sizes):>5} {max(sizes):>5}"
        )
    print("-" * 60)
    print(f"총 청크: {total_chunks}개 / 총 글자: {total_chars}")


if __name__ == "__main__":
    main()
